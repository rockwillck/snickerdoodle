"""Apache-2.0 Expressive Conversational Data Engine using openbmb/VoxCPM2.

Generates a diverse, single-voice expressive conversational corpus (questions, exclamations,
chuckles/laughs, sighs/breaths, hesitations/stutters, slow thoughtful & fast excited shifts,
whispers, empathy, serious tone) cloned cleanly from a CC-BY-4.0 LibriTTS-R anchor speaker.

CRITICAL: All style directions given to the VoxCPM2 teacher are STRIPPED from `text` before
saving — Snickerdoodle trains strictly on pure plain English text and learns to predict
expressive timing, speed, pauses, pitch inflection, and paralinguistic events automatically.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import re
import time

os.environ.pop("HSA_OVERRIDE_GFX_VERSION", None)
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import soundfile as sf

from snickerdoodle.features import SAMPLE_RATE, extract_features_np, resample_to_24k

# Style specs: (voxcpm_control_prefix, (arousal, valence, dominance), category_id)
STYLES: dict[str, tuple[str, tuple[float, float, float]]] = {
    "question": ("(curious, natural rising questioning tone)", (0.35, 0.15, -0.10)),
    "excited": ("(excited, enthusiastic, energetic, slightly faster)", (0.85, 0.80, 0.55)),
    "laugh": ("(amused, chuckling warmly, light genuine laugh)", (0.70, 0.90, 0.25)),
    "hesitate": ("(hesitant, thinking aloud, natural slight pause and stumble)", (-0.15, -0.05, -0.40)),
    "sigh": ("(soft audible sigh, relieved or tired, breathy)", (-0.45, -0.20, -0.30)),
    "slow_thoughtful": ("(slow, thoughtful, calm, deliberate pauses)", (-0.40, 0.10, 0.10)),
    "fast_urgent": ("(fast-paced, urgent, animated, breathless)", (0.90, 0.10, 0.50)),
    "whisper": ("(soft quiet whisper, gentle, breathy, intimate)", (-0.65, 0.15, -0.50)),
    "empathetic": ("(warm, gentle, comforting, caring tone)", (-0.20, 0.60, 0.05)),
    "serious": ("(serious, firm, clear, dramatic pause)", (0.20, -0.25, 0.70)),
    "sarcastic": ("(dry, mildly sarcastic, deadpan amused)", (0.10, -0.15, 0.45)),
    "conversational": ("(natural casual everyday conversation, warm)", (0.10, 0.30, 0.10)),
}


def build_prompt_bank(libritts_manifest: Path, target_count: int = 1200, seed: int = 1337) -> list[dict]:
    """Build a diverse, non-repetitive bank of plain-text conversational utterances."""
    rng = random.Random(seed)
    items: list[dict] = []

    # 1. Core high-signal conversational scripts directly pairing plain-text cues with real prosody
    seed_scripts: dict[str, list[str]] = {
        "question": [
            "Wait, seriously? You actually got that working on the first try?",
            "Hold on, did you just say it runs in fifteen milliseconds?",
            "Are you sure we took the right exit back there?",
            "Wait, why would anyone build it that way when there's a much simpler option?",
            "Do you remember where we put the spare charging cable?",
            "You're kidding me, right? It's already four in the morning?",
            "Could you check if the lights in the hallway are still on?",
            "What do you think happens if we push the speed even further?",
            "Didn't you tell me yesterday that the store closes at nine?",
            "Wait a second—is that rain outside, or is it just the wind?",
            "Have you ever noticed how quiet the whole neighborhood gets right before sunrise?",
            "Seriously though, how did you even figure that out so quickly?",
            "Wait, are we supposed to turn left at the bridge, or keep going straight?",
            "Is there any chance we can finish this before everyone wakes up?",
            "You didn't forget to save the file before restarting, did you?",
            "Hold everything—who left the coffee machine running all afternoon?",
            "Would you rather walk through the park, or take the shortcut down Main Street?",
            "Wait, can you hear that faint humming sound coming from the vent?",
            "Why does this always happen right when we're about to walk out the door?",
            "Did they actually send the updated schedule, or are we still guessing?",
            "Are you telling me this entire model fits in thirty megabytes?",
            "Wait, what was the name of that tiny bakery we visited last fall?",
            "Do you think it sounds more natural when we slow down the ending?",
            "Hold on, didn't we already test that exact setting ten minutes ago?",
            "Can you really tell the difference between the two recordings?",
        ],
        "excited": [
            "No way! That actually worked on the very first run!",
            "Oh, look at those numbers—that is way faster than we ever expected!",
            "Yes! Finally, after hours of debugging, it just clicked into place!",
            "Wait till you hear this—it sounds so clean!",
            "Whoa, hold on, we just hit seven hundred times real time!",
            "I can't believe how good this coffee turned out this morning!",
            "Let's go! Everything is green across the entire test suite!",
            "Oh my goodness, look at the view from up here—it's unbelievable!",
            "You have got to try this recipe, it's ridiculously good!",
            "Boom! Zero errors, zero fallbacks, straight onto the silicon!",
            "Wait, stop everything—we actually pulled it off!",
            "That was the cleanest run I have seen all week!",
            "Oh, I love this song! Turn it up a little bit!",
            "Seriously, this is going to change how we build local voice tools!",
            "Look how crisp that waveform is—not a single artifact!",
            "We made it! Right before the doors closed too!",
            "Oh, that's brilliant! Why didn't we think of that an hour ago!",
            "Watch this—press enter and listen to how fast it responds!",
        ],
        "laugh": [
            "Haha, wait—you actually thought I was being serious just now?",
            "Oh man, I can't stop laughing, that timing was way too perfect!",
            "Haha, okay, fair enough—you definitely got me on that one.",
            "Wait, really? Haha, no wonder it made that ridiculous noise!",
            "Oh come on, that is hilarious, you have to tell them what happened!",
            "Hehe, yeah, I probably shouldn't have pressed that button twice.",
            "Haha, well, at least now we know what not to do next time!",
            "Oh, that's too funny—the cat just stared at you and walked away?",
            "Haha, wait a second, let me catch my breath, that was genuinely amazing.",
            "Okay, haha, I admit it, your idea was way better than mine.",
            "Haha, classic—right when we say it's foolproof, it finds a new way to break!",
            "Oh, you're hilarious, I needed a good laugh today.",
            "Haha, look at its face, it has zero regrets about knocking that over!",
            "Wait, haha, did you really spend twenty minutes looking for glasses on your head?",
            "Haha, alright, alright, let's get back on track before we lose it again.",
        ],
        "hesitate": [
            "Um... wait, let me think about that for a second.",
            "I—I actually thought I had already sent that email this morning.",
            "Well, uh, it's a little more complicated than it looks on paper.",
            "Wait, I—I'm not totally sure if that's the right file or the backup.",
            "Hmm, um, maybe we should double-check the math before running it.",
            "Uh, hold on... where was I going with that thought?",
            "I mean, yeah, technically it works, but... um, it feels kind of fragile.",
            "Wait, b-before you close that window, can you check the last line?",
            "Um, so... funny story, I might have left the keys inside the car.",
            "Well, I—I guess we could try it, assuming nothing else breaks.",
            "Hmm... uh, let's see, there were three things I wanted to mention.",
            "Wait, did I... oh, right, never mind, I found it in the other folder.",
            "I—I don't really know how to explain it, it just sounded slightly off.",
            "Um, give me just a moment, my brain is still waking up.",
            "So, uh, long story short, we ended up taking the long way home.",
        ],
        "sigh": [
            "Ugh, finally... what a ridiculously long day that was.",
            "Whew, okay... we actually made it through all of that in one piece.",
            "Ah, man... I really thought that was going to be a quick five-minute fix.",
            "Okay, deep breath... let's start fresh and take it one step at a time.",
            "Sigh... yeah, I guess we'll just have to try again tomorrow morning.",
            "Whew, thank goodness—I honestly thought we lost all of our progress.",
            "Ugh, my eyes are so tired, I've been staring at this screen for hours.",
            "Ah... nothing beats sitting down with a warm cup of tea after a busy week.",
            "Well... I tried everything I could think of, and it still wouldn't budge.",
            "Whew, that was way closer than I would have liked.",
            "Okay... let's just breathe for a second and figure out what happened.",
            "Ah, finally some peace and quiet around here.",
        ],
        "slow_thoughtful": [
            "Hmm... if you look closely, there's actually a much simpler pattern underneath.",
            "Take your time... there's no rush to decide anything tonight.",
            "Let's think carefully... what happens when the signal drops near silence?",
            "Sometimes... the best solution is to step back and strip away everything extra.",
            "Notice how the rhythm changes... right before the end of a long sentence.",
            "I remember walking down that quiet street... years ago, right after the snow fell.",
            "Pause for a moment... and really listen to the texture of the voice.",
            "It's strange, isn't it... how a tiny shift in timing completely changes the meaning.",
            "First, we map the words... then we shape the rhythm... and finally, we build the sound.",
            "Wait... don't jump to conclusions just yet. Let the whole picture settle in.",
            "In the middle of the night... everything feels slower, clearer, and a little bit calmer.",
            "Think about it this way... speed is useless if the voice doesn't feel alive.",
        ],
        "fast_urgent": [
            "Wait wait wait, grab your jacket, the train leaves in three minutes!",
            "Quick, turn the stove down before the pan starts smoking!",
            "Hold on, don't click that yet—check the destination folder first!",
            "Come on, hurry up, the rain is starting to pour and the windows are open!",
            "Watch out! There's a bike coming right behind you on the left!",
            "Okay listen fast, here's the plan: you grab the bags, I'll get the car, meet me out front!",
            "Run, run, run—we can still catch the green light if we move right now!",
            "Wait, stop, check the meter—it's climbing way faster than it should!",
            "Quickly now, copy the backup before the battery hits zero!",
            "Hey, heads up, they just moved the meeting up by twenty minutes!",
        ],
        "whisper": [
            "Shh, keep your voice down, I think everyone else is still asleep.",
            "Hey... come over here for a second, I want to show you something.",
            "Don't say anything yet... just watch what happens next.",
            "Can you hear me okay if I talk really softly like this?",
            "Quiet... there's a deer standing right outside the kitchen window.",
            "Hey, just between us, I think this version sounds ten times better.",
            "Stay really still... I don't want to startle the bird on the railing.",
            "Psst... did you bring the surprise gift, or is it still in the trunk?",
            "Listen closely... you can barely hear the ocean from here.",
            "Let's tiptoe past the door so we don't wake the dog up.",
        ],
        "empathetic": [
            "Hey, it's completely okay. You did the best you could with what you had.",
            "I'm really sorry you had to deal with all of that today.",
            "Take a deep breath—we're going to sort this out together, no stress.",
            "Don't be so hard on yourself, honestly, anyone would have made that mistake.",
            "You've been working nonstop all week, you really deserve a break.",
            "I hear you, and it makes total sense why you're feeling frustrated right now.",
            "Whenever you're ready to talk about it, I'm right here listening.",
            "Hey, look how far you've already come—that's something to be proud of.",
            "It's alright if today didn't go as planned, tomorrow is a clean slate.",
            "Just rest for a bit, okay? Everything else can wait until morning.",
        ],
        "serious": [
            "Listen carefully. If we get this one detail right, everything else falls into place.",
            "We cannot afford any shortcuts here—every single assumption has to be verified.",
            "Stop and look at the data. The numbers are telling us a very clear story.",
            "Let's be completely honest about the trade-offs before we commit to this path.",
            "This part matters most. Without clean supervision, the model will never generalize.",
            "I need your full attention for the next two minutes.",
            "Do not guess—measure it directly on the target hardware first.",
            "There is a huge difference between something that demos well and something that lasts.",
            "Make sure the license on every single file is verified before it enters the pipeline.",
            "Keep the architecture simple, disciplined, and predictable from start to finish.",
        ],
        "sarcastic": [
            "Oh, wonderful—another unexpected update right in the middle of a deadline.",
            "Sure, because running a ten-billion parameter model on a watch sounds totally reasonable.",
            "Wow, who could have possibly predicted that skipping the test would cause a bug?",
            "Oh great, it started raining the exact second I left my umbrella at home.",
            "Yeah, totally, I definitely love debugging cryptic compiler messages at four in the morning.",
            "What a shock—the Wi-Fi went down right before the call started.",
            "Oh brilliant, let's add five more layers of abstraction, that always makes things faster.",
            "Right, because nothing says relaxing weekend like untangling a pile of cables.",
        ],
        "conversational": [
            "Yeah, so basically the whole idea is to keep the runtime super light and responsive.",
            "Honestly, once you hear how fast it responds, it's hard to go back to waiting on a server.",
            "I was thinking we could grab some lunch around noon and then finish up the rest.",
            "You know, it's actually kind of wild how much compute fits inside a tablet these days.",
            "Anyway, let me know how those samples sound when you get a chance to listen.",
            "By the way, I updated the config file so it caches everything automatically next time.",
            "To be fair, the first version always sounds a little rough before you scale up the data.",
            "So the trick is letting the small director handle timing while the vocoder focuses on clarity.",
            "Actually, now that I think about it, that explains why the pitch stayed flat earlier.",
            "Alright, let's see what happens when we feed it a completely unseen paragraph.",
        ],
    }

    for style, lines in seed_scripts.items():
        for txt in lines:
            items.append({"text": txt, "style": style})

    # 2. Expand to target_count by combining real diverse LibriTTS-R sentences (CC-BY-4.0)
    #    with natural conversational framing so vocabulary & phonetic coverage stay huge!
    libri_texts: list[str] = []
    if libritts_manifest.exists():
        for line in open(libritts_manifest, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            t = r["text"].strip()
            words = t.split()
            if 5 <= len(words) <= 18 and not any(ch in t for ch in "()[]{}0123456789"):
                libri_texts.append(t)
    rng.shuffle(libri_texts)

    # Style-appropriate plain-text conversational wrappers (no markup, pure natural English!)
    wrappers: dict[str, list[tuple[str, str]]] = {
        "question": [
            ("Wait, did you really hear that ", "?"),
            ("Hold on, are you sure ", "?"),
            ("Wait a second—why did ", "?"),
            ("Seriously? You mean ", "?"),
            ("Do you actually think ", "?"),
            ("", " — wait, is that right?"),
            ("", " Or did I miss something?"),
        ],
        "excited": [
            ("Oh, no way! ", "!"),
            ("Wait till you hear this—", "!"),
            ("Whoa, seriously, ", "!"),
            ("Yes! ", "!"),
            ("Oh, that's awesome—", "!"),
        ],
        "laugh": [
            ("Haha, wait—", ""),
            ("Oh man, haha, ", ""),
            ("Haha, can you believe ", "?"),
            ("Hehe, honestly, ", ""),
            ("", " Haha, that's hilarious!"),
        ],
        "hesitate": [
            ("Um... wait, ", ""),
            ("Well, uh, ", ""),
            ("I—I think ", ""),
            ("Hmm, um, maybe ", ""),
            ("Wait, I—I guess ", ""),
        ],
        "sigh": [
            ("Ugh, finally... ", ""),
            ("Whew, okay... ", ""),
            ("Ah, man... ", ""),
            ("Well... ", ""),
        ],
        "slow_thoughtful": [
            ("Hmm... ", ""),
            ("Think about it... ", ""),
            ("Wait... ", ""),
            ("Notice how ", ""),
        ],
        "fast_urgent": [
            ("Quick, listen—", "!"),
            ("Wait wait wait, ", "!"),
            ("Hurry, ", "!"),
        ],
        "whisper": [
            ("Shh... ", ""),
            ("Hey, quietly—", ""),
            ("Listen closely... ", ""),
        ],
        "empathetic": [
            ("Hey, it's okay. ", ""),
            ("Take a breath—", ""),
            ("Honestly, ", ""),
        ],
        "serious": [
            ("Listen carefully. ", ""),
            ("Make no mistake—", ""),
            ("", ""),
        ],
        "sarcastic": [
            ("Oh, wonderful—", ""),
            ("Sure, because ", ""),
            ("Oh great, ", ""),
        ],
        "conversational": [
            ("Yeah, so ", ""),
            ("Honestly, ", ""),
            ("By the way, ", ""),
            ("You know, ", ""),
            ("", ""),
        ],
    }

    style_weights = [
        ("question", 18),
        ("excited", 12),
        ("laugh", 12),
        ("hesitate", 12),
        ("sigh", 8),
        ("slow_thoughtful", 10),
        ("fast_urgent", 8),
        ("whisper", 7),
        ("empathetic", 7),
        ("serious", 8),
        ("sarcastic", 6),
        ("conversational", 12),
    ]
    weighted_styles = [s for s, w in style_weights for _ in range(w)]

    idx_lib = 0
    while len(items) < target_count and idx_lib < len(libri_texts):
        base = libri_texts[idx_lib]
        idx_lib += 1
        style = rng.choice(weighted_styles)
        # Preserve native questions/exclamations naturally!
        if base.endswith("?"):
            style = "question" if rng.random() < 0.7 else rng.choice(["laugh", "hesitate", "excited"])
            txt = base
        elif base.endswith("!"):
            style = "excited" if rng.random() < 0.6 else rng.choice(["fast_urgent", "laugh", "serious"])
            txt = base
        else:
            pre, suf = rng.choice(wrappers[style])
            body = base.rstrip(".!?")
            if pre and not pre.endswith((". ", "! ", "? ", "... ")):
                # Lowercase first char if continuing after comma/dash unless "I "
                if len(body) > 1 and body[0].isupper() and not body.startswith(("I ", "I'")):
                    body = body[0].lower() + body[1:]
            if suf and suf not in ("", " Haha, that's hilarious!", " — wait, is that right?", " Or did I miss something?"):
                txt = f"{pre}{body}{suf}"
            elif suf:
                txt = f"{pre}{body}.{suf}"
            else:
                txt = f"{pre}{body}."
        txt = re.sub(r"\s+", " ", txt).strip()
        if 12 <= len(txt) <= 180:
            items.append({"text": txt, "style": style})

    rng.shuffle(items)
    return items[:target_count]


def pick_anchor_wav(libritts_manifest: Path, out_wav: Path, preferred_speaker: str = "1116") -> Path:
    """Export one clean 4–6s studio clip from CC-BY-4.0 LibriTTS-R as our consistent voice anchor."""
    if out_wav.exists():
        return out_wav
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    best_rec = None
    for line in open(libritts_manifest, encoding="utf-8"):
        r = json.loads(line)
        if str(r["speaker_id"]) == preferred_speaker and 4.0 <= r["duration"] <= 6.5:
            best_rec = r
            break
    if best_rec is None:
        best_rec = json.loads(open(libritts_manifest, encoding="utf-8").readline())
    wav = np.load(best_rec["npz"])["wav"].astype(np.float32)
    sf.write(out_wav, wav, SAMPLE_RATE)
    print(f"Created voice anchor WAV ({best_rec['duration']:.2f}s, spk={best_rec['speaker_id']}) -> {out_wav}", flush=True)
    return out_wav


def analyze_expressive_acoustics(prosody: np.ndarray, text: str) -> dict:
    """Extract automatic audio-derived supervision (pauses, ending F0 slope, speech rate, breathiness)."""
    # prosody: [4, T] = [log_f0, voiced, norm_energy, norm_ap] at 100 Hz
    log_f0, voiced, norm_en, norm_ap = prosody[0], prosody[1], prosody[2], prosody[3]
    T = prosody.shape[1]

    # Detect internal silences (> 80 ms = 8 frames)
    silent = (voiced < 0.5) & (norm_en < -1.0)
    pauses_ms = []
    run = 0
    started_speech = False
    for s in silent:
        if not s:
            if started_speech and run >= 8:
                pauses_ms.append(run * 10)
            started_speech = True
            run = 0
        else:
            if started_speech:
                run += 1

    # Ending pitch slope over last 25 voiced frames (positive = rising question inflection!)
    v_idx = np.where(voiced > 0.5)[0]
    end_f0_slope = 0.0
    if len(v_idx) >= 12:
        tail = log_f0[v_idx[-min(25, len(v_idx)) :]]
        x = np.linspace(0.0, 1.0, len(tail))
        end_f0_slope = float(np.polyfit(x, tail, 1)[0])

    # High-aperiodicity voiced/unvoiced bursts (breaths, sighs, whispers, chuckles)
    ap_mean = float(np.mean(norm_ap))
    f0_std = float(np.std(log_f0[v_idx])) if len(v_idx) >= 5 else 0.0
    words = max(1, len(text.split()))
    words_per_sec = words / max(0.3, T / 100.0)

    return {
        "n_internal_pauses": len(pauses_ms),
        "max_pause_ms": max(pauses_ms) if pauses_ms else 0,
        "end_f0_slope": round(end_f0_slope, 4),
        "f0_std": round(f0_std, 4),
        "ap_mean": round(ap_mean, 4),
        "words_per_sec": round(words_per_sec, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--libritts-manifest", type=Path, default=Path("data/libritts_r_24k/train_manifest.jsonl"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/expressive_voxcpm2"))
    ap.add_argument("--count", type=int, default=1000, help="Number of expressive conversational clips to generate")
    ap.add_argument("--timesteps", type=int, default=7, help="VoxCPM2 diffusion timesteps (7 = fast & crisp)")
    ap.add_argument("--anchor-speaker", type=str, default="1116")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    clips_dir = args.out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / "manifest.jsonl"

    anchor_wav = pick_anchor_wav(args.libritts_manifest, args.out_dir / "anchor_voice.wav", args.anchor_speaker)
    prompts = build_prompt_bank(args.libritts_manifest, target_count=args.count)
    print(f"Prepared {len(prompts)} diverse plain-text expressive prompts across {len(STYLES)} styles.", flush=True)

    # Load already-done IDs for seamless resume
    done: dict[str, dict] = {}
    if manifest_path.exists():
        for line in open(manifest_path, encoding="utf-8"):
            if line.strip():
                rec = json.loads(line)
                done[rec["id"]] = rec
    print(f"Resuming: {len(done)}/{len(prompts)} already generated.", flush=True)

    if len(done) >= len(prompts):
        print("All expressive clips already generated!", flush=True)
        return

    from voxcpm import VoxCPM

    print("Loading openbmb/VoxCPM2 (Apache 2.0) on Radeon 8060S...", flush=True)
    model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False)

    t_start = time.perf_counter()
    new_audio_sec = 0.0
    generated_now = 0

    with open(manifest_path, "a", encoding="utf-8") as mf:
        for i, item in enumerate(prompts):
            utt_id = f"expr_{i:05d}"
            if utt_id in done:
                continue
            plain_text = item["text"]
            style = item["style"]
            ctrl_prefix, avd = STYLES[style]
            teacher_prompt = f"{ctrl_prefix} {plain_text}"

            try:
                wav48 = model.generate(
                    text=teacher_prompt,
                    reference_wav_path=str(anchor_wav),
                    cfg_value=2.0,
                    inference_timesteps=args.timesteps,
                    retry_badcase=True,
                    retry_badcase_max_times=2,
                )
                wav24 = resample_to_24k(wav48, 48000)
                dur = len(wav24) / SAMPLE_RATE
                if dur < 0.8 or dur > 14.0 or np.isnan(wav24).any():
                    continue

                feats = extract_features_np(wav24, use_pyworld=True)
                npz_path = clips_dir / f"{utt_id}.npz"
                np.savez(
                    npz_path,
                    mel=feats["mel"].astype(np.float16),
                    prosody=feats["prosody"].astype(np.float16),
                    wav=feats["wav"].astype(np.float32),
                )
                stats = analyze_expressive_acoustics(feats["prosody"], plain_text)
                rec = {
                    "id": utt_id,
                    "speaker_id": args.anchor_speaker,
                    "text": plain_text,  # PURE PLAIN TEXT — zero markup!
                    "style": style,
                    "avd": list(avd),
                    "duration": round(dur, 3),
                    "frames": int(feats["mel"].shape[1]),
                    "npz": str(npz_path),
                    **stats,
                }
                mf.write(json.dumps(rec) + "\n")
                mf.flush()
                done[utt_id] = rec
                new_audio_sec += dur
                generated_now += 1

                # Save a few raw sample WAVs for easy listening audit
                if i < 6:
                    sf.write(args.out_dir / f"preview_{i:02d}_{style}.wav", wav24, SAMPLE_RATE)

                if generated_now % 25 == 0 or generated_now <= 3:
                    elapsed = time.perf_counter() - t_start
                    rate = generated_now / max(elapsed, 1e-6)
                    rem = len(prompts) - len(done)
                    eta_min = (rem / max(rate, 1e-6)) / 60.0
                    total_hrs = sum(r["duration"] for r in done.values()) / 3600.0
                    print(
                        f"[{len(done):4d}/{len(prompts)}] {total_hrs:.2f}h audio | style={style:15s} "
                        f"| end_f0={stats['end_f0_slope']:+.2f} | wps={stats['words_per_sec']:.1f} "
                        f"| {new_audio_sec/max(elapsed,1e-6):.2f}x RT | ETA {eta_min:.1f} min",
                        flush=True,
                    )
            except Exception as e:
                print(f"[WARN] Skipped {utt_id}: {e}", flush=True)

    total_hrs = sum(r["duration"] for r in done.values()) / 3600.0
    print(f"Expressive corpus complete: {len(done)} clips ({total_hrs:.2f} hrs) -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
