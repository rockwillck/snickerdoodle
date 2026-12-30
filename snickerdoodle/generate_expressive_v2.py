"""Snickerdoodle v2 Apache-2.0 Expressive Multi-Voice & Multi-Accent Data Engine (VoxCPM2 Voice Design).

Key v2 upgrades:
- ZERO literal 'haha', 'hehe', 'sigh', 'ugh' markup-like words! Expressivity is embedded naturally
  in ordinary plain English (witty/bemused tone, subtle scoffs/chuckles, strong rising questions,
  energetic exclamations, clear audible under-the-breath delivery).
- Diverse Voice Design across masculine/feminine, gravelly/smooth, breathy/projected, AND all 7 accents
  (american, british, scottish_irish, south_asian, australian, east_asian, french) — NO fixed speaker lock!
- Gentle loudness-floor preservation so soft/under-the-breath words stay intimate AND clearly audible.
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
from snickerdoodle.generate_expressive import analyze_expressive_acoustics
from snickerdoodle.prepare_vctk import gentle_audible_floor
from snickerdoodle.traits import accent_vector, extract_timbre_traits

# Voice Design profiles: (description for VoxCPM2 teacher ONLY, accent_key)
VOICE_PROFILES: list[tuple[str, str]] = [
    ("warm natural American female voice", "american"),
    ("deep resonant American male voice", "american"),
    ("slightly gravelly raspy American male voice", "american"),
    ("bright clear young American female voice", "american"),
    ("crisp articulate British female voice, English accent", "british"),
    ("warm baritone British male voice, English accent", "british"),
    ("gravelly mature British male voice, English accent", "british"),
    ("soft warm Scottish male voice, Scottish accent", "scottish_irish"),
    ("lively expressive Irish female voice, Irish accent", "scottish_irish"),
    ("clear warm Australian female voice, Australian accent", "australian"),
    ("casual friendly Australian male voice, Australian accent", "australian"),
    ("clear articulate Indian English female voice, South Asian accent", "south_asian"),
    ("warm resonant Indian English male voice, South Asian accent", "south_asian"),
    ("gentle clear East Asian accented English female voice", "east_asian"),
    ("calm thoughtful East Asian accented English male voice", "east_asian"),
    ("warm expressive French accented English female voice", "french"),
    ("smooth slightly gravelly French accented English male voice", "french"),
]

# Delivery styles: (teacher direction stripped from text, (arousal, valence, dominance))
# NOTE: Emphasis on strong ? rising pitch, punchy ! excitement, subtle embedded amusement (NO 'haha'!),
# and clearly audible soft under-the-breath delivery!
STYLES_V2: dict[str, tuple[str, tuple[float, float, float]]] = {
    "question_strong": ("curious, unmistakable rising questioning intonation at the end", (0.45, 0.20, -0.10)),
    "question_disbelief": ("surprised, incredulous rising question tone, expressive pitch lift", (0.70, 0.15, 0.10)),
    "excited": ("genuinely excited, enthusiastic, energetic bright pitch swings, lively", (0.90, 0.85, 0.60)),
    "amused_chuckle": ("lightly amused, subtle warm chuckle or bemused scoff under a smiling voice", (0.65, 0.88, 0.25)),
    "bemused_dry": ("wryly amused, subtle scoffing breath, playfully skeptical", (0.30, 0.50, 0.35)),
    "sigh_clear": ("soft audible relieved exhale then speaking clearly and gently under the breath", (-0.35, -0.10, -0.25)),
    "hesitate": ("thinking aloud, natural slight hesitation and pause mid-sentence", (-0.10, -0.05, -0.35)),
    "slow_thoughtful": ("slow, calm, thoughtful deliberate phrasing with natural pauses", (-0.40, 0.10, 0.15)),
    "fast_urgent": ("fast-paced, urgent, animated, energetic", (0.90, 0.10, 0.55)),
    "warm_intimate": ("soft, close, gentle breathy voice, still clear and intelligible", (-0.50, 0.45, -0.30)),
    "serious": ("firm, grounded, serious emphasis with clear cadence", (0.20, -0.25, 0.70)),
    "conversational": ("natural relaxed everyday conversation, warm and lively", (0.15, 0.30, 0.10)),
}


def build_clean_v2_prompts(libri_manifest: Path, target_count: int = 900, seed: int = 2026) -> list[dict]:
    """Build 100% plain-English prompts with ZERO literal 'haha'/'hehe'/'sigh' words."""
    rng = random.Random(seed)
    items: list[dict] = []

    seed_scripts: dict[str, list[str]] = {
        "question_strong": [
            "Wait, seriously? You actually got that running on the first try?",
            "Hold on, did you just say it finishes in forty milliseconds?",
            "Are you completely sure we took the right exit back there?",
            "Could you check whether the porch light is still on?",
            "Do you remember where we left the spare charger yesterday?",
            "Wait, are we supposed to turn left at the bridge, or go straight?",
            "Is there any real chance we finish this before dinner?",
            "Have you noticed how quiet the street gets right before a storm?",
            "Did they send the revised schedule yet, or are we still waiting?",
            "Can you hear that faint clicking noise coming from the fan?",
            "Would you rather walk through the park, or take the train?",
            "Why would anyone complicate it when the simple version works better?",
            "Wait, did you really memorize the entire route without a map?",
            "Are we meeting at the coffee shop on the corner, or upstairs?",
            "Did you hear what she said right before the meeting ended?",
            "Is that actually snow starting to fall outside the window?",
            "Hold on, didn't we test that exact hypothesis twenty minutes ago?",
            "Wait, how on earth did you fit the whole model in forty megabytes?",
            "You didn't forget to bring the keys inside with you, did you?",
            "Can you tell a real difference between the first clip and the second?",
        ],
        "question_disbelief": [
            "Wait, you're telling me it's already three in the afternoon?",
            "Seriously? Nobody noticed the door was unlocked all night?",
            "Hold everything—you actually drove all the way back just for that?",
            "Are you kidding me? It started pouring the second we stepped outside?",
            "Wait a second, they moved the deadline up by an entire week?",
            "No way—you solved that bug in three lines of code?",
            "You really stayed up until sunrise just to watch the launch?",
            "Hold on, that tiny little box is powering the entire studio?",
            "Wait, they actually approved the whole proposal on the spot?",
            "Are you seriously telling me you've never tried mango sticky rice?",
        ],
        "excited": [
            "No way! That worked on the very first run!",
            "Look at those numbers—this is way faster than we ever hoped!",
            "Yes! Everything just clicked into place at the exact same moment!",
            "Wait till you hear this—it sounds unbelievably clean!",
            "Oh, look at the view from up here, you can see the entire coastline!",
            "You have got to taste this bread while it's still warm from the oven!",
            "We made it! Right before the train doors slid shut too!",
            "That was easily the cleanest breakthrough we've had all month!",
            "Oh, turn that song up—I haven't heard this track in years!",
            "Press play right now and listen to how crisp that voice sounds!",
            "I can't believe it—zero errors across the entire pipeline!",
            "Oh, that's brilliant! Why didn't we try that approach hours ago!",
            "Watch what happens when we blend the British and French sliders together!",
            "Finally! After all those experiments, the phase locked in completely!",
        ],
        "amused_chuckle": [
            "Oh come on, you actually thought I was being serious just now?",
            "Wait, you spent twenty minutes looking for glasses on your own head?",
            "The cat knocked your mug off the desk and just stared right at you?",
            "Okay, fair enough—you definitely got me on that one.",
            "Right when we call something foolproof, it invents a brand new way to break.",
            "I probably shouldn't have pressed that big red button twice.",
            "At least now we have a very clear list of what not to do next time.",
            "Wait, you tried to unlock your front door with your office badge again?",
            "Okay, I admit it, your version was ten times smarter than mine.",
            "You can't possibly expect me to keep a straight face after hearing that.",
            "Of course it only starts working the exact second someone walks over to look.",
            "That timing was so absurdly perfect I couldn't have scripted it.",
            "Tell me you at least took a picture before it fell over.",
            "Well, that definitely explains why everyone in the room went quiet.",
        ],
        "bemused_dry": [
            "Oh, wonderful—another mandatory restart right in the middle of a deadline.",
            "Sure, because running a ten-billion parameter model on a watch sounds totally practical.",
            "What a shock—the connection dropped the exact second the presentation began.",
            "Right, nothing says relaxing weekend like untangling forty identical cables.",
            "Oh brilliant, let's add six more layers of abstraction, that always helps.",
            "Naturally, it started raining five minutes after I left my umbrella at home.",
            "Well, that's certainly one creative interpretation of the instructions.",
            "I'm sure ignoring that warning message won't come back to haunt us later.",
        ],
        "sigh_clear": [
            "Finally... what a ridiculously long day that was.",
            "Okay... we actually made it through all of that in one piece.",
            "Man... I really thought that was going to be a quick five-minute fix.",
            "Alright, deep breath... let's start fresh and take it one step at a time.",
            "Thank goodness—I honestly thought we lost the whole afternoon's work.",
            "My eyes are so tired, I've been staring at this monitor for hours.",
            "Nothing beats sitting down with a warm cup of tea after a hectic week.",
            "Well... I tried every single trick I knew, and it still refused to budge.",
            "That was way closer than I ever wanted it to be.",
            "Finally some real peace and quiet around here.",
        ],
        "hesitate": [
            "Wait, I—I actually thought I had already sent that message this morning.",
            "Well, it's a little more complicated than it looks on the surface.",
            "Wait, I'm not completely sure if that's the updated file or the old backup.",
            "Maybe we should double-check the numbers before launching the full run.",
            "Hold on... where was I going with that thought a second ago?",
            "I mean, technically it works, but... it still feels slightly fragile.",
            "Before you close that tab, can you check the very last line?",
            "So... funny story, I might have locked the spare keys inside the trunk.",
            "Wait, did I... oh, right, never mind, it was sitting right beside me.",
            "I don't really know how to describe it, the rhythm just felt slightly off.",
        ],
        "slow_thoughtful": [
            "If you look closely, there is actually a much simpler pattern underneath.",
            "Take your time... there is no rush to decide anything tonight.",
            "Think carefully... what happens to the voice when energy drops near silence?",
            "Sometimes the best move is to step back and strip away everything unnecessary.",
            "Notice how the pitch bends right before the final word of a question.",
            "It is strange, isn't it, how a tiny shift in pacing changes the entire feeling.",
            "First we shape the rhythm, then we lock the pitch, and finally we build the sound.",
            "Don't jump to conclusions just yet—let the whole idea settle for a moment.",
        ],
        "fast_urgent": [
            "Wait wait wait, grab your jacket, the train leaves in three minutes!",
            "Quick, turn the burner down before the pan starts smoking!",
            "Hold on, don't press enter yet—check the output directory first!",
            "Come on, hurry up, the rain is pouring and the car windows are open!",
            "Watch out! There's a cyclist coming right up behind you on the left!",
            "Okay listen fast: you grab the bags, I'll pull the car around, meet me outside!",
            "Heads up, they just moved the call earlier by twenty minutes!",
            "Quickly now, save the checkpoint before the power flickers again!",
        ],
        "warm_intimate": [
            "Keep your voice down for a second, everyone else is still asleep.",
            "Come over here, I want to show you something really neat.",
            "Hey, it's completely okay. You did the best you could with what you had.",
            "Take a slow breath—we're going to sort this out together, no stress.",
            "Quiet... there's a fox standing right at the edge of the garden.",
            "Just between us, this new version sounds miles ahead of the old one.",
            "Don't be so hard on yourself, honestly, anyone would have missed that detail.",
            "Whenever you're ready to talk about it, I'm right here listening.",
        ],
        "serious": [
            "Listen carefully. If we get this one piece right, everything else falls into place.",
            "We cannot afford shortcuts here—every single assumption needs real measurement.",
            "Stop and look at the metrics. The numbers are telling a very clear story.",
            "Do not guess—benchmark it directly on the target silicon first.",
            "Make sure the license on every dataset is verified before touching it.",
            "Keep the architecture clean, compact, and predictable from start to finish.",
        ],
        "conversational": [
            "Yeah, so basically the whole goal is keeping the runtime tiny and instant.",
            "Honestly, once you get used to forty-millisecond local speech, cloud lag feels ancient.",
            "I was thinking we could grab lunch around noon and wrap up the rest afterward.",
            "By the way, you can blend accents and gravel smoothly with the new voice sliders.",
            "Actually, now that I think about it, predicting pitch before mel makes total sense.",
            "Alright, let's see how this handles a completely unseen paragraph.",
        ],
    }

    for style, lines in seed_scripts.items():
        for txt in lines:
            items.append({"text": txt, "style": style})

    # Pull diverse real sentences from LibriTTS-R (CC-BY-4.0) and frame naturally (ZERO 'haha'/'sigh'!)
    libri_texts: list[str] = []
    if libri_manifest.exists():
        for line in open(libri_manifest, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            t = r["text"].strip()
            words = t.split()
            if 5 <= len(words) <= 16 and not any(ch in t for ch in "()[]{}0123456789"):
                libri_texts.append(t)
    rng.shuffle(libri_texts)

    wrappers: dict[str, list[tuple[str, str]]] = {
        "question_strong": [
            ("Wait, are you sure ", "?"),
            ("Hold on, did you say ", "?"),
            ("Do you really think ", "?"),
            ("Wait—why did ", "?"),
            ("", " — wait, is that right?"),
        ],
        "question_disbelief": [
            ("Seriously? You mean ", "?"),
            ("Wait a second—", "?"),
            ("Are you telling me ", "?"),
        ],
        "excited": [
            ("No way! ", "!"),
            ("Oh, listen to this—", "!"),
            ("Whoa, ", "!"),
            ("Look at that—", "!"),
        ],
        "amused_chuckle": [
            ("Oh come on, ", ""),
            ("Wait, you really believe ", "?"),
            ("Honestly, ", " — I can't believe that happened!"),
            ("Fair enough, ", ""),
        ],
        "bemused_dry": [
            ("Oh, wonderful—", ""),
            ("What a surprise, ", ""),
            ("Naturally, ", ""),
        ],
        "sigh_clear": [
            ("Finally... ", ""),
            ("Well... ", ""),
            ("Okay... ", ""),
        ],
        "hesitate": [
            ("Wait, I—I think ", ""),
            ("Well, maybe ", ""),
            ("Hold on... ", ""),
        ],
        "slow_thoughtful": [
            ("Think about it... ", ""),
            ("Notice how ", ""),
            ("Take a moment—", ""),
        ],
        "fast_urgent": [
            ("Quick, listen—", "!"),
            ("Wait wait wait, ", "!"),
            ("Hurry, ", "!"),
        ],
        "warm_intimate": [
            ("Hey, quietly—", ""),
            ("Listen closely... ", ""),
            ("Hey, it's okay. ", ""),
        ],
        "serious": [("Listen carefully. ", ""), ("", "")],
        "conversational": [("Yeah, so ", ""), ("Honestly, ", ""), ("By the way, ", ""), ("", "")],
    }

    style_weights = [
        ("question_strong", 18),
        ("question_disbelief", 12),
        ("excited", 15),
        ("amused_chuckle", 14),
        ("bemused_dry", 8),
        ("sigh_clear", 10),
        ("hesitate", 10),
        ("slow_thoughtful", 8),
        ("fast_urgent", 8),
        ("warm_intimate", 8),
        ("serious", 7),
        ("conversational", 10),
    ]
    weighted_styles = [s for s, w in style_weights for _ in range(w)]

    idx_l = 0
    while len(items) < target_count and idx_l < len(libri_texts):
        base = libri_texts[idx_l]
        idx_l += 1
        style = rng.choice(weighted_styles)
        if base.endswith("?"):
            style = rng.choice(["question_strong", "question_disbelief", "amused_chuckle"])
            txt = base
        elif base.endswith("!"):
            style = rng.choice(["excited", "fast_urgent", "amused_chuckle"])
            txt = base
        else:
            pre, suf = rng.choice(wrappers[style])
            body = base.rstrip(".!?")
            if pre and not pre.endswith((". ", "! ", "? ", "... ")):
                if len(body) > 1 and body[0].isupper() and not body.startswith(("I ", "I'")):
                    body = body[0].lower() + body[1:]
            if suf and len(suf) == 1:
                txt = f"{pre}{body}{suf}"
            elif suf:
                txt = f"{pre}{body}{suf}"
            else:
                txt = f"{pre}{body}."
        txt = re.sub(r"\s+", " ", txt).strip()
        if 12 <= len(txt) <= 170:
            items.append({"text": txt, "style": style})

    rng.shuffle(items)
    # Assign balanced diverse Voice Design profiles across all 7 accents & genders/timbres
    for i, item in enumerate(items):
        v_desc, acc_key = VOICE_PROFILES[i % len(VOICE_PROFILES)]
        item["voice_desc"] = v_desc
        item["accent"] = acc_key
    return items[:target_count]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--libritts-manifest", type=Path, default=Path("data/libritts_r_24k/train_manifest.jsonl"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/expressive_v2"))
    ap.add_argument("--count", type=int, default=900)
    ap.add_argument("--timesteps", type=int, default=7)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    clips_dir = args.out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / "manifest.jsonl"

    prompts = build_clean_v2_prompts(args.libritts_manifest, target_count=args.count)
    print(f"Prepared {len(prompts)} clean plain-text expressive prompts across {len(VOICE_PROFILES)} voice profiles & {len(STYLES_V2)} styles.", flush=True)

    done: dict[str, dict] = {}
    if manifest_path.exists():
        for line in open(manifest_path, encoding="utf-8"):
            if line.strip():
                rec = json.loads(line)
                done[rec["id"]] = rec
    print(f"Resuming: {len(done)}/{len(prompts)} already generated.", flush=True)
    if len(done) >= len(prompts):
        return

    from voxcpm import VoxCPM

    print("Loading openbmb/VoxCPM2 (Apache 2.0 Voice Design mode) on Radeon 8060S...", flush=True)
    model = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False)

    t_start = time.perf_counter()
    new_audio_sec = 0.0
    gen_now = 0

    with open(manifest_path, "a", encoding="utf-8") as mf:
        for i, item in enumerate(prompts):
            utt_id = f"v2expr_{i:05d}"
            if utt_id in done:
                continue
            plain_text = item["text"]
            style = item["style"]
            v_desc = item["voice_desc"]
            acc_key = item["accent"]
            style_dir, avd = STYLES_V2[style]
            # VoxCPM2 Voice Design prompt: (voice anatomy + accent + delivery style) plain_text
            # Everything in parentheses is STRIPPED from saved text!
            teacher_prompt = f"({v_desc}, {style_dir}) {plain_text}"

            try:
                wav48 = model.generate(
                    text=teacher_prompt,
                    cfg_value=2.0,
                    inference_timesteps=args.timesteps,
                    retry_badcase=True,
                    retry_badcase_max_times=2,
                )
                wav24 = gentle_audible_floor(resample_to_24k(wav48, 48000), target_min_rms=0.065)
                dur = len(wav24) / SAMPLE_RATE
                if dur < 0.8 or dur > 13.0 or np.isnan(wav24).any():
                    continue

                feats = extract_features_np(wav24, use_pyworld=True)
                timbre = extract_timbre_traits(feats["mel"], feats["prosody"], feats["wav"])
                acc_vec = accent_vector(acc_key)
                traits = np.concatenate([timbre, acc_vec], axis=0).tolist()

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
                    "speaker_id": f"v2prof_{i % len(VOICE_PROFILES):02d}",
                    "text": plain_text,  # PURE PLAIN ENGLISH — zero tags, zero literal 'haha'!
                    "style": style,
                    "accent": acc_key,
                    "avd": list(avd),
                    "traits": [round(float(x), 4) for x in traits],
                    "duration": round(dur, 3),
                    "frames": int(feats["mel"].shape[1]),
                    "npz": str(npz_path),
                    **stats,
                }
                mf.write(json.dumps(rec) + "\n")
                mf.flush()
                done[utt_id] = rec
                new_audio_sec += dur
                gen_now += 1

                if i < 8:
                    sf.write(args.out_dir / f"preview_{i:02d}_{acc_key}_{style}.wav", wav24, SAMPLE_RATE)

                if gen_now % 25 == 0 or gen_now <= 3:
                    elapsed = time.perf_counter() - t_start
                    rate = gen_now / max(elapsed, 1e-6)
                    rem = len(prompts) - len(done)
                    eta_min = (rem / max(rate, 1e-6)) / 60.0
                    tot_h = sum(r["duration"] for r in done.values()) / 3600.0
                    print(
                        f"[{len(done):4d}/{len(prompts)}] {tot_h:.2f}h | {acc_key:13s} | {style:18s} "
                        f"| fem={timbre[0]:+.2f} grav={timbre[1]:.2f} | end_f0={stats['end_f0_slope']:+.2f} "
                        f"| {new_audio_sec/max(elapsed,1e-6):.2f}x RT | ETA {eta_min:.1f} min",
                        flush=True,
                    )
            except Exception as e:
                print(f"[WARN] Skipped {utt_id}: {e}", flush=True)

    tot_h = sum(r["duration"] for r in done.values()) / 3600.0
    print(f"v2 expressive corpus complete: {len(done)} clips ({tot_h:.2f} hrs) -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
