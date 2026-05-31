#!/usr/bin/env python3
"""
Entropic: information-driven variable-rate media playback

Dynamically adjusts playback speed per-word based on linguistic surprisal
(via LLMs) and acoustic clarity (via Whisper). Speeds up predictable
filler and silence, while slowing down for dense, surprising, or mumbled speech.
"""

import argparse
import math
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from wordfreq import zipf_frequency


def compute_surprisal_llm(words: list[dict], model_name: str, device: str) -> list[float]:
    """Contextual surprisal via a causal LM with sliding window for long inputs."""
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    model.eval()

    text = " ".join(w["word"] for w in words)
    encoding = tokenizer(text, return_offsets_mapping=True, return_tensors="pt")
    all_ids = encoding["input_ids"][0]
    offsets = encoding["offset_mapping"][0].tolist()
    n_tokens = len(all_ids)

    max_len = getattr(model.config, "max_position_embeddings", 1024)
    stride = max_len // 2

    # compute per-token surprisal with sliding window
    token_surprisals = [None] * n_tokens

    for start in range(0, n_tokens, stride):
        end = min(start + max_len, n_tokens)
        chunk_ids = all_ids[start:end].unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(chunk_ids).logits[0]

        log_probs = torch.log_softmax(logits, dim=-1)

        record_from = 0 if start == 0 else stride
        for i in range(record_from, end - start):
            global_idx = start + i
            if token_surprisals[global_idx] is not None:
                continue
            if i == 0:
                # first token — no prior context
                continue
            token_id = all_ids[global_idx].item()
            token_surprisals[global_idx] = -log_probs[i - 1, token_id].item() / math.log(2)

        if end == n_tokens:
            break

    for i in range(1, n_tokens):
        assert token_surprisals[i] is not None, f"token {i} was not covered by sliding window"

    # map tokens to words, excluding trailing punctuation so its
    # surprisal doesn't count (punctuation stays in the LLM input)
    word_char_to_idx = {}
    pos = 0
    for i, w in enumerate(words):
        content_len = len(w["word"].rstrip(".,;:!?\""))
        for j in range(content_len):
            word_char_to_idx[pos + j] = i
        pos += len(w["word"]) + 1

    word_surprisals = [0.0] * len(words)
    word_token_counts = [0] * len(words)
    for tok_idx, (tok_start, tok_end) in enumerate(offsets):
        if tok_start == tok_end:
            continue
        wi = None
        for c in range(tok_start, tok_end):
            if c in word_char_to_idx:
                wi = word_char_to_idx[c]
                break
        if wi is None:
            continue
        if token_surprisals[tok_idx] is not None:
            word_surprisals[wi] += token_surprisals[tok_idx]
            word_token_counts[wi] += 1

    for i in range(len(words)):
        if word_token_counts[i] == 0:
            word_surprisals[i] = compute_surprisal(words[i]["word"])

    return word_surprisals


def load_audio(path: str) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return audio, sr


def transcribe(audio_path: str, device: str = "cpu",
               whisper_model: str = "base.en",
               language: str = "en",
               uncertainty_model: str | None = None) -> list[dict]:
    import whisperx
    from faster_whisper import WhisperModel
    from tqdm import tqdm

    model = whisperx.load_model(whisper_model, device=device, compute_type="float32",
                                language=language)
    audio = whisperx.load_audio(audio_path)

    pbar = tqdm(total=100, desc="Transcribing", unit="%",
                bar_format="{l_bar}{bar}| {n:.0f}%")
    def _progress(pct):
        pbar.n = pct
        pbar.refresh()

    result = model.transcribe(audio, batch_size=8, language=language,
                              progress_callback=_progress)
    pbar.n = 100
    pbar.refresh()
    pbar.close()

    align_model, metadata = whisperx.load_align_model(language_code=language, device=device)
    result = whisperx.align(
        result["segments"], align_model, metadata, audio, device, return_char_alignments=False
    )

    # Get token-level word probabilities. When uncertainty_model is set,
    # a separate (typically weaker) model is used — its lower confidence
    # on mumbled/unclear words is a better signal than the main model's
    # own probabilities.
    prob_model_name = uncertainty_model or whisper_model
    label = prob_model_name if uncertainty_model else f"{whisper_model} (self)"
    print(f"Extracting word-level token probabilities: {label}...")
    if uncertainty_model:
        fw_model = WhisperModel(uncertainty_model, device=device, compute_type="float32")
    else:
        fw_model = model.model  # reuse already-loaded main model

    fw_segments, _ = fw_model.transcribe(
        audio_path, beam_size=5, language=language,
        word_timestamps=True, vad_filter=True,
    )

    # Build (start, end, probability) intervals
    fw_intervals = []
    for seg in fw_segments:
        if seg.words:
            for w in seg.words:
                fw_intervals.append((w.start, w.end, w.probability))

    words = []
    fw_cursor = 0
    n_fw = len(fw_intervals)
    for seg in result["segments"]:
        for w in seg.get("words", []):
            if "start" not in w or "end" not in w:
                continue
            ws, we = w["start"], w["end"]
            # advance cursor past intervals that end before this word
            while fw_cursor < n_fw and fw_intervals[fw_cursor][1] < ws:
                fw_cursor += 1
            # collect min probability among all overlapping uncertainty-model words
            prob = 1.0
            found = False
            i = fw_cursor
            while i < n_fw and fw_intervals[i][0] < we:
                found = True
                prob = min(prob, fw_intervals[i][2])
                i += 1
            if not found:
                prob = 0.1  # uncertainty model didn't detect a word here
            words.append({
                "word": w["word"].strip().lower(),
                "start": ws,
                "end": we,
                "score": round(prob, 4),
            })
    return words


def compute_surprisal(word: str, language: str = "en") -> float:
    zf = zipf_frequency(word, language)
    if zf == 0.0:
        return 20.0
    log2_prob = (zf - 9) * math.log2(10)
    return -log2_prob


def assign_speeds_vbr(words: list[dict], target_speed: float,
                      min_speed: float, max_speed: float,
                      gap_durations: list[float], silence_speed: float | None = None) -> None:
    """Assign per-word speeds to deliver constant information rate in the output.

    Each word's output duration is proportional to its information content
    (surprisal + clarity_penalty). Speeds are clamped to [min_speed, max_speed]
    and the budget is rebalanced among unclamped words.
    """
    durations = np.array([w["end"] - w["start"] for w in words])
    infos = np.array([w["surprisal"] + w.get("clarity_penalty", 0.0) for w in words])

    total_gap_dur = sum(gap_durations)
    total_word_dur = float(durations.sum())
    target_output = (total_word_dur + total_gap_dur) / target_speed
    gap_speed = silence_speed if silence_speed is not None else target_speed
    gap_output = total_gap_dur / gap_speed
    word_budget = target_output - gap_output

    total_info = float(infos.sum())
    if total_info <= 0:
        for w in words:
            w["speed"] = round(target_speed, 2)
        words[0]["_gap_speed"] = round(float(gap_speed), 2)
        return

    # Binary-search for the scaling constant k such that
    #   sum(dur[i] / clamp(k/info[i], min, max)) = word_budget.
    # Each word's output duration is proportional to its information
    # content; k scales the speed=1/duration relationship.
    safe_infos = np.maximum(infos, 1e-12)

    def output_dur(k: float) -> float:
        s = np.clip(k / safe_infos, min_speed, max_speed)
        return float((durations / s).sum())

    min_output = output_dur(1e9)   # all → max_speed
    max_output = output_dur(1e-9)  # all → min_speed

    if word_budget <= min_output:
        speeds = np.full(len(words), max_speed)
    elif word_budget >= max_output:
        speeds = np.full(len(words), min_speed)
    else:
        # find k that gives word_budget via binary search
        k_lo = min_speed * safe_infos.min() * 0.1
        k_hi = max_speed * safe_infos.max() * 10.0
        for _ in range(20):
            if output_dur(k_lo) <= word_budget:
                break
            k_lo *= 0.5
        for _ in range(20):
            if output_dur(k_hi) >= word_budget:
                break
            k_hi *= 2.0
        for _ in range(80):
            k_mid = (k_lo + k_hi) / 2.0
            if output_dur(k_mid) > word_budget:
                k_lo = k_mid
            else:
                k_hi = k_mid
        k = (k_lo + k_hi) / 2.0
        speeds = np.clip(k / safe_infos, min_speed, max_speed)

    for i, w in enumerate(words):
        w["speed"] = round(float(speeds[i]), 2)

    words[0]["_gap_speed"] = round(float(gap_speed), 2)


def assign_speeds_skiplow(words: list[dict], threshold: float,
                          min_speed: float, max_speed: float,
                          silence_speed: float) -> None:
    """Enhanced skip-silences: speed up low-information-rate segments.

    Words with info rate >= threshold (bits/s) stay at min_speed (typically 1x).
    Words below get sped up so their output info rate reaches threshold,
    capped at max_speed.
    """
    for w in words:
        dur = w["end"] - w["start"]
        w_max = max_speed

        if dur <= 0:
            w["speed"] = min_speed
            continue
        info = w["surprisal"] + w.get("clarity_penalty", 0.0)
        input_rate = info / dur
        if input_rate >= threshold:
            w["speed"] = round(min_speed, 2)
        else:
            desired = dur * threshold / max(info, 1e-6)
            w["speed"] = round(max(min(desired, w_max), min_speed), 2)

    words[0]["_gap_speed"] = round(silence_speed, 2)


def compute_skiplow_threshold(words: list[dict], target_speed: float,
                              min_speed: float, max_speed: float,
                              silence_speed: float, total_duration: float,
                              gap_duration: float) -> float:
    """Binary search for the skiplow threshold that achieves target_speed."""
    target_output = total_duration / target_speed
    gap_output = gap_duration / silence_speed
    word_target = target_output - gap_output

    total_word_dur = sum(w["end"] - w["start"] for w in words)
    if total_word_dur / min_speed <= word_target:
        return 0.0

    lo, hi = 0.0, 5000.0
    for _ in range(100):
        mid = (lo + hi) / 2
        output = 0.0
        for w in words:
            dur = w["end"] - w["start"]
            w_max = max_speed
            if dur <= 0:
                output += dur / min_speed
                continue
            info = w["surprisal"] + w.get("clarity_penalty", 0.0)
            rate = info / dur
            if rate >= mid:
                output += dur / min_speed
            else:
                speed = max(min(dur * mid / max(info, 1e-6), w_max), min_speed)
                output += dur / speed
        if output > word_target:
            lo = mid
        else:
            hi = mid
    return round((lo + hi) / 2, 1)



def remap_time(old_time: float, time_map: list[tuple[float, float, float, float]]) -> float:
    """Map a timestamp from original timeline to the new (stretched) timeline.

    time_map entries are (old_start, old_end, new_start, new_end).
    """
    for old_start, old_end, new_start, new_end in time_map:
        if old_time <= old_start:
            return new_start
        if old_time <= old_end:
            t = (old_time - old_start) / (old_end - old_start) if old_end > old_start else 0.0
            return new_start + t * (new_end - new_start)
    if time_map:
        return time_map[-1][3]
    return old_time



def _load_rubberband():
    """Load librubberband via ctypes and set up function signatures."""
    import ctypes
    import ctypes.util

    lib = ctypes.CDLL(ctypes.util.find_library("rubberband") or "librubberband.so")
    float_p = ctypes.POINTER(ctypes.c_float)
    float_pp = ctypes.POINTER(float_p)

    lib.rubberband_new.restype = ctypes.c_void_p
    lib.rubberband_new.argtypes = [
        ctypes.c_uint, ctypes.c_uint, ctypes.c_int, ctypes.c_double, ctypes.c_double]
    lib.rubberband_delete.argtypes = [ctypes.c_void_p]
    lib.rubberband_set_time_ratio.argtypes = [ctypes.c_void_p, ctypes.c_double]
    lib.rubberband_get_preferred_start_pad.restype = ctypes.c_uint
    lib.rubberband_get_preferred_start_pad.argtypes = [ctypes.c_void_p]
    lib.rubberband_get_start_delay.restype = ctypes.c_uint
    lib.rubberband_get_start_delay.argtypes = [ctypes.c_void_p]
    lib.rubberband_set_max_process_size.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    lib.rubberband_process.argtypes = [ctypes.c_void_p, float_pp, ctypes.c_uint, ctypes.c_int]
    lib.rubberband_available.restype = ctypes.c_int
    lib.rubberband_available.argtypes = [ctypes.c_void_p]
    lib.rubberband_retrieve.restype = ctypes.c_uint
    lib.rubberband_retrieve.argtypes = [ctypes.c_void_p, float_pp, ctypes.c_uint]
    return lib, float_p




def process_audio(audio: np.ndarray, sr: int, words: list[dict],
                  total_duration: float) -> tuple[np.ndarray, list[tuple[float, float, float, float]]]:
    """Time-stretch audio via rubberband C library in real-time R3 mode.

    Uses setTimeRatio at each segment boundary and tracks actual output
    positions — no vendored patch needed.
    """
    import ctypes

    lib, float_p = _load_rubberband()
    REALTIME = 0x00000001
    FINER = 0x20000000
    BLOCK = 1024

    gap_speed = words[0].get("_gap_speed", 2.0)

    # build segments: (start_sample, end_sample, speed, word_or_None)
    segments = []
    prev_end = 0
    for w in words:
        ws = int(w["start"] * sr)
        we = int(w["end"] * sr)
        if ws > prev_end:
            segments.append((prev_end, ws, gap_speed, None))
        segments.append((ws, we, w["speed"], w))
        prev_end = we
    if prev_end < len(audio):
        segments.append((prev_end, len(audio), gap_speed, None))

    state = lib.rubberband_new(sr, 1, REALTIME | FINER, 1.0 / gap_speed, 1.0)
    lib.rubberband_set_max_process_size(state, BLOCK)
    pad = lib.rubberband_get_preferred_start_pad(state)
    to_drop = lib.rubberband_get_start_delay(state)

    output_chunks = []
    total_output = 0
    retrieve_buf = np.zeros(BLOCK * 4, dtype=np.float32)
    retrieve_ptr = retrieve_buf.ctypes.data_as(float_p)
    retrieve_ch = (float_p * 1)(retrieve_ptr)

    def drain():
        nonlocal total_output, to_drop
        while True:
            avail = lib.rubberband_available(state)
            if avail <= 0:
                break
            if to_drop > 0:
                drop_n = min(to_drop, avail, len(retrieve_buf))
                lib.rubberband_retrieve(state, retrieve_ch, drop_n)
                to_drop -= drop_n
                continue
            n = min(avail, len(retrieve_buf))
            got = lib.rubberband_retrieve(state, retrieve_ch, n)
            if got > 0:
                output_chunks.append(retrieve_buf[:got].copy())
                total_output += got

    def feed(samples, final=False):
        buf = samples.ctypes.data_as(float_p)
        ch = (float_p * 1)(buf)
        lib.rubberband_process(state, ch, len(samples), int(final))
        drain()

    # prime the stretcher
    if pad > 0:
        silence = np.zeros(pad, dtype=np.float32)
        feed(silence)

    # process each segment, recording actual output positions at boundaries
    actual_positions = {0: 0}
    for i, (seg_start, seg_end, speed, w) in enumerate(segments):
        lib.rubberband_set_time_ratio(state, 1.0 / speed)
        is_last = (i == len(segments) - 1)

        pos = seg_start
        while pos < seg_end:
            chunk_end = min(pos + BLOCK, seg_end)
            chunk = audio[pos:chunk_end].astype(np.float32, copy=False)
            feed(chunk, final=(is_last and chunk_end == seg_end))
            pos = chunk_end

        actual_positions[seg_end] = total_output

    drain()
    lib.rubberband_delete(state)

    result = np.concatenate(output_chunks) if output_chunks else np.array([], dtype=np.float32)

    # build time map from actual output positions
    time_map = []
    for seg_start, seg_end, speed, w in segments:
        new_start = actual_positions.get(seg_start, seg_start) / sr
        new_end = actual_positions.get(seg_end, seg_end) / sr
        time_map.append((seg_start / sr, seg_end / sr, new_start, new_end))
        if w is not None:
            w["new_start"] = new_start
            w["new_end"] = new_end

    return result, time_map


def _ass_timestamp(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def _speed_to_ass_color(speed: float, min_speed: float, max_speed: float) -> str:
    """Map speed to ASS color (BGR format). Slow=blue, fast=red, mid=white."""
    if max_speed <= min_speed:
        t = 0.5
    else:
        t = (speed - min_speed) / (max_speed - min_speed)
    t = max(0.0, min(1.0, t))
    # slow (t=0) → blue (FF9030), mid → white, fast (t=1) → red (3030FF)
    if t < 0.5:
        u = t * 2
        r = int(0x30 + u * (0xFF - 0x30))
        g = int(0x90 + u * (0xFF - 0x90))
        b = 0xFF
    else:
        u = (t - 0.5) * 2
        r = 0xFF
        g = int(0xFF - u * (0xFF - 0x30))
        b = int(0xFF - u * (0xFF - 0x30))
    return f"&H00{b:02X}{g:02X}{r:02X}"


def generate_subtitles(words: list[dict], video_width: int, video_height: int) -> str:
    """Generate ASS subtitle content showing each word with its speed."""
    min_speed = min(w["speed"] for w in words)
    max_speed = max(w["speed"] for w in words)
    font_size = max(24, video_height // 20)

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {video_width}
PlayResY: {video_height}

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Word,Arial,{font_size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,3,1,2,20,20,30,1
Style: Speed,Arial,{font_size // 2},&H00AAAAAA,&H00FFFFFF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,2,1,2,20,20,{30 + font_size + 5},1
Style: Detail,Arial,{font_size // 3},&H00888888,&H00FFFFFF,&H00000000,&H80000000,0,0,0,0,100,100,0,0,1,2,1,2,20,20,{30 + font_size + font_size // 2 + 10},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []
    for w in words:
        new_start = w.get("new_start", w["start"])
        new_end = w.get("new_end", w["end"])
        if new_end - new_start < 0.02:
            continue

        color = _speed_to_ass_color(w["speed"], min_speed, max_speed)
        start_ts = _ass_timestamp(new_start)
        end_ts = _ass_timestamp(new_end)

        events.append(
            f"Dialogue: 0,{start_ts},{end_ts},Word,,0,0,0,,"
            f"{{\\c{color}}}{w['word']}"
        )
        events.append(
            f"Dialogue: 0,{start_ts},{end_ts},Speed,,0,0,0,,"
            f"{{\\c{color}}}{w['speed']:.1f}x"
        )
        surp = w.get("surprisal", 0)
        penalty = w.get("clarity_penalty", 0.0)
        total = surp + penalty
        penalty_str = f" ({surp:.1f}+{penalty:.1f})" if penalty > 0.05 else ""
        events.append(
            f"Dialogue: 0,{start_ts},{end_ts},Detail,,0,0,0,,"
            f"{total:.1f}b{penalty_str}"
        )

    return header + "\n".join(events) + "\n"


def process_video(input_path: str, output_path: str, processed_audio: np.ndarray,
                  sr: int, time_map: list[tuple[float, float, float]],
                  subtitle_content: str | None = None) -> None:
    """Retime video using mkvmerge timecodes, then mux with processed audio."""
    import av
    import tempfile, subprocess, os

    # read frame timestamps in presentation order and remap
    in_container = av.open(input_path)
    in_video = in_container.streams.video[0]
    frame_pts = []
    for packet in in_container.demux(in_video):
        if packet.pts is not None:
            frame_pts.append(float(packet.pts * in_video.time_base))
    in_container.close()
    frame_pts.sort()
    timecodes_ms = [f"{remap_time(t, time_map) * 1000:.3f}" for t in frame_pts]

    # write timecodes v2 file
    tmp_tc = tempfile.NamedTemporaryFile(mode='w', suffix=".txt", delete=False)
    tmp_tc.write("# timecode format v2\n")
    tmp_tc.write("\n".join(timecodes_ms))
    tmp_tc.close()

    # extract video stream (no re-encode)
    tmp_video_raw = tempfile.NamedTemporaryFile(suffix=".mkv", delete=False)
    tmp_video_raw.close()
    subprocess.run([
        "ffmpeg", "-y", "-i", input_path, "-an", "-c:v", "copy", tmp_video_raw.name,
    ], capture_output=True, check=True)

    # remux with new timecodes
    tmp_video_retimed = tempfile.NamedTemporaryFile(suffix=".mkv", delete=False)
    tmp_video_retimed.close()
    r = subprocess.run([
        "mkvmerge", "-o", tmp_video_retimed.name,
        "--timestamps", f"0:{tmp_tc.name}", tmp_video_raw.name,
    ], capture_output=True)
    if r.returncode > 1:
        raise RuntimeError(f"mkvmerge failed ({r.returncode}): {r.stdout.decode()} {r.stderr.decode()}")

    # write processed audio
    tmp_audio = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    tmp_audio.close()
    sf.write(tmp_audio.name, processed_audio, sr)

    # mux video + audio (burn in subtitles if provided)
    cleanup = [tmp_tc.name, tmp_video_raw.name, tmp_video_retimed.name, tmp_audio.name]
    if subtitle_content:
        tmp_sub = tempfile.NamedTemporaryFile(mode='w', suffix=".ass", delete=False)
        tmp_sub.write(subtitle_content)
        tmp_sub.close()
        cleanup.append(tmp_sub.name)
        subprocess.run([
            "ffmpeg", "-y", "-i", tmp_video_retimed.name, "-i", tmp_audio.name,
            "-vf", f"ass={tmp_sub.name}",
            "-c:v", "libsvtav1", "-preset", "8", "-crf", "30",
            "-c:a", "aac", "-shortest", output_path,
        ], capture_output=True, check=True)
    else:
        subprocess.run([
            "ffmpeg", "-y", "-i", tmp_video_retimed.name, "-i", tmp_audio.name,
            "-c:v", "copy", "-c:a", "aac", "-shortest", output_path,
        ], capture_output=True, check=True)

    for f in cleanup:
        os.unlink(f)


def main():
    parser = argparse.ArgumentParser(description="Entropic: variable-rate audio by word surprisal")
    parser.add_argument("input", help="Input audio file (mp3, wav, etc.)")
    parser.add_argument("-o", "--output", default=None, help="Output wav file")
    parser.add_argument("--mode", choices=["skiplow", "vbr"], default="vbr",
                        help="Speed assignment mode. skiplow: keep speech at 1x, "
                             "speed up low-info segments. vbr (default): "
                             "target average speed with min/max clamp.")
    parser.add_argument("-s", "--speed", type=float, default=None,
                        help="Target average speed. In skiplow mode, auto-computes threshold "
                             "to achieve this speed. In vbr mode, the target speed. Default: 2")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Min info rate (bits/s) before speedup kicks in (skiplow mode). "
                             "Overrides --speed. Lower = more at 1x.")
    parser.add_argument("--min-speed", type=float, default=None,
                        help="Minimum playback speed. Default: 1.0")
    parser.add_argument("--max-speed", type=float, default=None,
                        help="Maximum playback speed. Default: 3.5")
    parser.add_argument("--silence-speed", type=float, default=None,
                        help="Playback speed for silence/gaps. Default: max-speed")
    parser.add_argument("--subtitles", action="store_true",
                        help="Generate subtitles showing each word and its speed. "
                             "For video: burned into output. For audio-only: saved as .ass file beside output.")
    parser.add_argument("--model", default="gpt2",
                        help="Causal LM for contextual surprisal (e.g. gpt2, distilgpt2). "
                             "Use --model none for unigram-only surprisal. Default: gpt2")
    parser.add_argument("--clarity", type=float, default=1.5,
                        help="Clarity penalty strength. Higher = slow down more for unclear speech. "
                             "0 = ignore confidence scores.")
    parser.add_argument("--rarity", type=float, default=0.1,
                        help="Weight for unigram rarity bonus when using --model. "
                             "Adds rarity*unigram_surprisal to contextual surprisal so "
                             "unfamiliar words get more time regardless of context. "
                             "0 = pure contextual, 1 = equal blend. Default: 0.1")
    parser.add_argument("--device", default="cpu", help="Device for whisperx / LM (cpu or cuda)")
    parser.add_argument("--transcript", default=None,
                        help="Transcript JSON path (default: <input>.transcript.json). "
                             "Loaded if it exists, written after transcription.")
    parser.add_argument("--whisper-model", default="turbo",
                        help="WhisperX model for transcription (tiny.en, base.en, small.en, "
                             "medium.en, large-v3, turbo). Default: turbo")
    parser.add_argument("--uncertainty-model", default=None,
                        help="Separate model for word-level confidence scores. "
                             "A weaker model (e.g. tiny.en) will show lower confidence on "
                             "mumbled or unclear speech. Default: same as --whisper-model")
    parser.add_argument("--no-cache", action="store_true", help="Force re-transcription even if transcript exists")
    parser.add_argument("--language", default="en",
                        help="Language code for transcription, alignment, and word frequency. Default: en")
    args = parser.parse_args()

    input_path = Path(args.input)
    video_extensions = {".mp4", ".mkv", ".webm", ".avi", ".mov"}
    is_video = input_path.suffix.lower() in video_extensions
    if args.output is None:
        if is_video:
            args.output = str(input_path.with_stem(input_path.stem + "_entropic").with_suffix(".mp4"))
        else:
            args.output = str(input_path.with_stem(input_path.stem + "_entropic").with_suffix(".wav"))
    if args.transcript is None:
        args.transcript = str(input_path.with_suffix(".transcript.json"))
    transcript_path = Path(args.transcript)

    # for video, extract audio to a temp wav for whisperx
    if is_video:
        import tempfile, subprocess
        audio_tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        audio_tmp.close()
        subprocess.run(["ffmpeg", "-y", "-i", str(input_path), "-vn", "-ac", "1",
                        "-ar", "16000", audio_tmp.name],
                       capture_output=True, check=True)
        audio_source = audio_tmp.name
        print(f"Loading video: {input_path}")
    else:
        audio_source = str(input_path)
        audio_tmp = None
        print(f"Loading audio: {input_path}")

    audio, sr = load_audio(audio_source)
    duration = len(audio) / sr
    print(f"  Duration: {duration:.1f}s, Sample rate: {sr}")

    if transcript_path.exists() and not args.no_cache:
        print(f"Loading cached transcript: {transcript_path}")
        with open(transcript_path) as f:
            cached = json.load(f)
        if isinstance(cached, dict) and "words" in cached:
            words = cached["words"]
        else:
            words = cached
        for w in words:
            w.pop("surprisal", None)
            w.pop("speed", None)
            w.pop("_gap_speed", None)
            w.pop("new_start", None)
            w.pop("new_end", None)
            w.pop("clarity_penalty", None)
        print(f"  Found {len(words)} words")
    else:
        print("Transcribing with WhisperX...")
        words = transcribe(audio_source, device=args.device,
                           whisper_model=args.whisper_model,
                           language=args.language,
                           uncertainty_model=args.uncertainty_model)
        print(f"  Found {len(words)} words")

    if not words:
        print("No words found in transcription. Exiting.")
        sys.exit(1)

    unigram_surprisals = [compute_surprisal(w["word"], args.language) for w in words]

    if args.model and args.model.lower() != "none":
        print(f"Computing contextual surprisal with {args.model}...")
        contextual = compute_surprisal_llm(words, args.model, args.device)
        surprisals = [c + args.rarity * u for c, u in zip(contextual, unigram_surprisals)]
        print(f"  Rarity weight: {args.rarity} (contextual + {args.rarity}×unigram)")
    else:
        print("Computing unigram surprisal...")
        contextual = None
        surprisals = unigram_surprisals

    raw_scores = [w.get("score", 1.0) for w in words]
    smoothed_scores = []
    for i in range(len(raw_scores)):
        start_idx = max(0, i - 1)
        end_idx = min(len(raw_scores), i + 2)
        window = raw_scores[start_idx:end_idx]
        smoothed_scores.append(sum(window) / len(window))

    for i, (w, s) in enumerate(zip(words, surprisals)):
        w["surprisal"] = round(s, 2)
        w["surprisal_unigram"] = round(unigram_surprisals[i], 2)
        if contextual is not None:
            w["surprisal_contextual"] = round(contextual[i], 2)
        dur = w["end"] - w["start"]
        if dur <= 0:
            dur = 0.01

        confidence = smoothed_scores[i]

        if args.clarity == 0:
            clarity_penalty = 0.0
        else:
            # penalty in log2-space (bits): directly addable to surprisal.
            # Low-confidence words get penalized so they receive more time.
            # -log2(confidence) is the surprisal of the word being correctly
            # recognized — naturally small when confidence is high.
            clarity_penalty = min(args.clarity * math.log2(1.0 / max(confidence, 0.05)), 32.0)

        w["clarity_penalty"] = round(clarity_penalty, 2)

    gap_durations = []
    prev_end = 0.0
    for w in words:
        if w["start"] > prev_end:
            gap_durations.append(w["start"] - prev_end)
        prev_end = w["end"]
    trailing = duration - prev_end
    if trailing > 0:
        gap_durations.append(trailing)

    total_info = sum(w["surprisal"] + w.get("clarity_penalty", 0.0) for w in words)
    total_word_dur = sum(w["end"] - w["start"] for w in words)
    input_rate = total_info / total_word_dur if total_word_dur > 0 else 0
    print(f"  Total information: {total_info:.0f} bits across {len(words)} words")
    print(f"  Input info rate: {input_rate:.1f} bits/s (over speech)")

    total_gap_dur = sum(gap_durations)

    if args.mode == "skiplow":
        min_speed = args.min_speed if args.min_speed is not None else 1.0
        max_speed = args.max_speed if args.max_speed is not None else 3.5
        silence_speed = args.silence_speed if args.silence_speed is not None else max_speed

        if args.threshold is not None:
            threshold = args.threshold
        else:
            target_speed = args.speed if args.speed is not None else 2
            threshold = compute_skiplow_threshold(
                words, target_speed, min_speed, max_speed,
                silence_speed, duration, total_gap_dur)
            print(f"  Auto threshold for {target_speed:.1f}x target: {threshold:.0f} bits/s")

        assign_speeds_skiplow(words, threshold, min_speed, max_speed, silence_speed)

        speeds = [w["speed"] for w in words]
        at_base = sum(1 for s in speeds if s <= min_speed)
        sped_up = len(speeds) - at_base
        print(f"  Mode: skiplow (threshold={threshold:.0f} bits/s, "
              f"speed range={min_speed:.1f}x–{max_speed:.1f}x)")
        print(f"  Words at {min_speed:.0f}x: {at_base}/{len(speeds)} ({at_base/len(speeds):.0%}), "
              f"sped up: {sped_up} ({sped_up/len(speeds):.0%})")
        if sped_up > 0:
            fast_speeds = [s for s in speeds if s > min_speed]
            print(f"  Sped-up range: {min(fast_speeds):.2f}x – {max(fast_speeds):.2f}x")
        print(f"  Gap speed: {words[0].get('_gap_speed', '?')}x")
    else:
        target_speed = args.speed if args.speed is not None else 2
        min_speed = args.min_speed if args.min_speed is not None else 1.0
        max_speed = args.max_speed if args.max_speed is not None else 3.5
        silence_speed = args.silence_speed if args.silence_speed is not None else max_speed
        assign_speeds_vbr(words, target_speed, min_speed, max_speed, gap_durations,
                          silence_speed=silence_speed)

        speeds = [w["speed"] for w in words]
        print(f"  Speed range: {min(speeds):.2f}x – {max(speeds):.2f}x "
              f"(target: {target_speed}x, clamp: {min_speed}–{max_speed})")
        print(f"  Gap speed: {words[0].get('_gap_speed', '?')}x")

    print("Time-stretching audio...")
    result, time_map = process_audio(audio, sr, words, duration)

    new_duration = len(result) / sr
    actual_speed = duration / new_duration
    output_word_dur = sum((w.get("new_end", w["end"]) - w.get("new_start", w["start"]))
                         for w in words)
    output_rate = total_info / output_word_dur if output_word_dur > 0 else 0
    print(f"  Output: {new_duration:.1f}s ({actual_speed:.2f}x actual average)")
    print(f"  Output info rate: {output_rate:.1f} bits/s (over speech)")

    if is_video:
        sub_content = None
        if args.subtitles:
            import av as _av
            _c = _av.open(str(input_path))
            _v = _c.streams.video[0]
            sub_content = generate_subtitles(words, _v.width, _v.height)
            _c.close()
        print("Retiming video...")
        process_video(str(input_path), args.output, result, sr, time_map,
                      subtitle_content=sub_content)
    else:
        sf.write(args.output, result, sr)
        if args.subtitles:
            sub_content = generate_subtitles(words, 1920, 1080)
            sub_path = str(Path(args.output).with_suffix(".ass"))
            with open(sub_path, "w") as f:
                f.write(sub_content)
            print(f"  Subtitles: {sub_path}")

    if audio_tmp is not None:
        import os
        os.unlink(audio_tmp.name)

    print(f"  Saved: {args.output}")

    with open(args.transcript, "w") as f:
        json.dump(words, f, indent=2)
    print(f"  Transcript: {args.transcript}")

    print("\nSample words (sorted by speed, fast → slow):")
    sorted_words = sorted(words, key=lambda w: -w["speed"])
    for w in sorted_words[:5]:
        dur = w["end"] - w["start"]
        eff = w["surprisal"] + w.get("clarity_penalty", 0.0)
        rate = eff / dur if dur > 0 else 0
        cp = f" ({w['surprisal']:.0f}+{w.get('clarity_penalty',0):.1f})" if w.get("clarity_penalty", 0.0) > 0.05 else ""
        print(f"  {w['word']:>15s}  rate={rate:5.0f}b/s  speed={w['speed']:.2f}x{cp}")
    print("  ...")
    for w in sorted_words[-5:]:
        dur = w["end"] - w["start"]
        eff = w["surprisal"] + w.get("clarity_penalty", 0.0)
        rate = eff / dur if dur > 0 else 0
        cp = f" ({w['surprisal']:.0f}+{w.get('clarity_penalty',0):.1f})" if w.get("clarity_penalty", 0.0) > 0.05 else ""
        print(f"  {w['word']:>15s}  rate={rate:5.0f}b/s  speed={w['speed']:.2f}x{cp}")


if __name__ == "__main__":
    main()
