# A 10-point drop from layer looping mostly went away when I rotated the answer options

I tried the training-free looping trick from *Training-Free Looped Transformers* (arXiv 2605.23872)
on Qwen2.5-0.5B-Instruct, on a laptop CPU. The trick re-runs a block of middle layers at inference
time with damped steps, `h ← h + (B(h) − h)/K`, K times, with no training. I wanted to know whether
it raises multiple-choice accuracy on a model this small.

I found no improvement I could tell apart from noise.

Then I noticed how much the result depended on scoring. With the usual first-token scoring (argmax
over the logits of the letters A–E), every damped setting came out 10 to 14 points below the
baseline, with very small p-values. The damped models had also picked up a strong preference for
one letter. When I rotated the answer options through all five positions and combined the five
runs, the gap for the two settings I re-tested was somewhere between +0.2 and −3.4 points,
depending on how the runs are combined.

After this, I would check option rotations before trusting a first-letter score for any change to
a model's internals (looping, layer skipping, merging, steering, quantisation).

## Setup

- Model: `Qwen/Qwen2.5-0.5B-Instruct` (24 layers), float32, CPU.
- Data: CommonsenseQA validation, all 1,221 questions, no sampling or exclusions.
- Prompt: question, five options, "Answer with the letter of the correct option only.", in the model's chat template.
- Prediction: argmax of the next-token logits over the five single tokens "A" to "E" (no leading
  space). Log-probabilities are normalised over those five logits only.
- Configurations, fixed before the run:

| name | what it does | layers executed |
|---|---|---|
| `base` | unmodified | 24 |
| `damp_10_14_k2` | layers 10–13, damped, 2 passes | 28 |
| `damp_6_18_k2` | layers 6–17, damped, 2 passes | 36 |
| `damp_6_18_k3` | layers 6–17, damped, 3 passes | 48 |
| `rep_10_14_k2` | layers 10–13 simply repeated twice (control) | 28 |
| `skip_10_14` | layers 10–13 skipped (positive control: known to hurt) | 20 |

I picked the layer ranges and K myself. Layers 6–17 with 3 passes copies the loop settings of
Inkling-2-Mini, a model that was trained with its loop; the rest are guesses. I did not replicate
the paper's procedure for choosing layers. The paper reports gains of about 1 to 2.6 points on
models of 4B parameters and larger, and I have not checked whether it tested anything this small.
Layer numbers are zero-based, so "layers 10–13" is four layers. `identity_check.py` checks that
K=1 gives the same logits as the unmodified model on one test sentence (largest difference 1.1e-05 on a logit range of
33; output in `identity_check_out.txt`).

## Original option order (pre-registered)

| config | accuracy | diff vs base | 95% CI | predictions that differ from base |
|---|---|---|---|---|
| base | 54.7% | — | — | — |
| damp_10_14_k2 | 44.6% | −10.1 | −12.7 to −7.5 | 393 (32.2%) |
| damp_6_18_k2 | 41.0% | −13.7 | −16.4 to −10.9 | 488 (40.0%) |
| damp_6_18_k3 | 41.4% | −13.3 | −16.1 to −10.6 | 479 (39.2%) |
| rep_10_14_k2 | 43.7% | −11.0 | | 458 (37.5%) |
| skip_10_14 | 20.8% | −33.9 | | 985 (80.7%) |

Paired exact McNemar with Holm correction over the three damped configs: all three "HURTS"
(Holm p between 1.9e-21 and 4.6e-14). The intervals here and below are normal-approximation
intervals for the paired difference, not adjusted for multiple comparisons. Full output is in
`score_out.txt`.

The mean log-probability of the correct answer had barely moved despite the accuracy drop (−1.50
for base, −1.47 to −1.52 for the damped configs), so I looked at the predictions themselves. The
letters had moved. The two 6–17 configs answered "A" 622
and 474 times against 237 for base, `damp_10_14_k2` went to "B" (574 against 389), and all three
almost stopped answering "E" (42, 15 and 0 against 169). `letter_counts.py` prints these counts.

## Rotating the options (pre-registered follow-up)

I re-ran each question with the option contents cyclically shifted by 1, 2, 3 and 4 positions, so
every option content appears once under every letter. The debiased score for an option is its mean
log-probability across the five rotations, and the highest mean wins. I did not re-run
`damp_6_18_k3` (its first-run result was close to k2 and each config costs hours on this CPU) or
the repeat control, so I cannot say whether damping matters here or plain repetition would behave
the same way.

| config | original order | mean of the 5 single rotations | debiased (mean log-prob) | diff vs base (debiased) |
|---|---|---|---|---|
| base | 54.7% | 52.2% | 56.0% | — |
| damp_10_14_k2 | 44.6% | 43.9% | 54.1% | −2.0 (CI −3.7 to −0.3; p 0.031, Holm 0.062) |
| damp_6_18_k2 | 41.0% | 41.9% | 56.3% | +0.2 (CI −0.8 to +1.3; p 0.76) |

Neither comparison passed Holm correction. The scorer's pre-registered label for both is "no
detectable difference; original drop mainly measurement artifact". That label was fixed before the
run and I would word it more carefully now: for `damp_10_14_k2` the call is borderline, since its
unadjusted interval excludes zero, and a non-significant test does not show there is no loss. Full
output is in `score_perm_out.txt`.

Letters chosen across the four new rotations (4,884 answers per config). If answers followed
content alone, these counts would be close to uniform, since each content sits under each letter
close to equally often:

| config | A | B | C | D | E |
|---|---|---|---|---|---|
| base | 972 | 1496 | 933 | 853 | 630 |
| damp_10_14_k2 | 476 | 2228 | 1220 | 816 | 144 |
| damp_6_18_k2 | 2569 | 937 | 665 | 662 | 51 |

The unmodified model has a letter preference too (it favours B). That is probably part of why its
debiased accuracy (56.0%) is above its original-order accuracy (54.7%). Averaging five runs also
acts as an ensemble.

## Voting instead of averaging (post hoc, not pre-registered)

Averaging log-probabilities over five rotations is also a five-run ensemble, so the rotation result
mixes two things: cancelling letter preference and ensembling. This was raised in review after the
rotation results were in, and I added a second scoring. Each rotation votes for one option content
and the content with the most votes wins (a plurality, although the script is called
`majority_vote.py`), with ties broken by mean log-prob.

| config | plurality-vote accuracy | diff vs base | base-only-right / config-only-right | McNemar p (unadjusted) |
|---|---|---|---|---|
| base | 56.8% | — | — | — |
| damp_10_14_k2 | 53.3% | −3.4 | 107 / 65 | 0.0017 |
| damp_6_18_k2 | 55.1% | −1.6 | 54 / 34 | 0.042 |

Under voting, `damp_10_14_k2` is worse than base (p 0.0017). Voting is an ensemble too, and each
rotation's vote still carries that rotation's letter preference. I don't know which of the two
scorings is closer to the effect I wanted to measure, and a third method could land outside this
range. I report both tables and have left the pre-registered verdict as it was.

## Accuracy by answer position (post hoc, added after a reader asked)

A reader of the first write-up asked whether the letter preference was still there inside each
rotation, hidden by the average. It is. These numbers use single forward passes with no combining,
pooled over all five rotations, so each config has 1,221 questions with the correct answer under
each letter.

| config | correct answer under A | B | C | D | E | share of all answers that are "A" |
|---|---|---|---|---|---|---|
| base | 53.1% | 70.1% | 51.6% | 47.7% | 38.2% | 19.8% |
| damp_10_14_k2 | 30.5% | 82.7% | 54.9% | 38.9% | 12.4% | 9.5% |
| damp_6_18_k2 | 82.4% | 50.9% | 39.5% | 31.9% | 4.7% | 52.3% |

`damp_6_18_k2` gets 82.4% right when the correct answer sits under "A" and 4.7% when it sits under
"E". `damp_10_14_k2` peaks at "B" instead (82.7% right there, 12.4% under "E"), and "B" takes 45.9% of
its answers. The unmodified
model is uneven too (38.2% to 70.1%), but both looped configs are far more so. Averaging over
rotations cancels this in the score. It does not remove it from the model.

Accuracy per single rotation shows little of this, because every rotation has correct answers
under every letter: 49.5% to 54.7% for base, 43.1% to 44.6% for `damp_10_14_k2`, and 40.9% to
43.3% for `damp_6_18_k2`. `position_breakdown.py` prints all of these.

## What I take from this

On this model and dataset, with these layer ranges, training-free damped looping gave no accuracy
gain I could detect under any scoring I used. The one positive number is +0.2 points, well inside
its interval.

For the two configs I rotated, the 10–14 point drop shrank to between +0.2 and −3.4 points once
five rotations were combined. The letter counts show a large shift in letter preference, and I
think that explains most of the drop, but combining rotations also ensembles, so I cannot separate
the two cleanly. The voting analysis finds a loss for `damp_10_14_k2`.

In a single forward pass the damped model does still answer worse: about 42–44% averaged over
rotations, against 52% for base. Combining rotations helps explain the score change but costs five
runs per question.

I only tested one model and one dataset, with layer ranges I picked myself. Inference was
deterministic. Rotation only cancels letter preference that is independent of content. The
pre-registration estimated that the first run could reliably detect differences of about 3 points
or more, so it was not designed to detect a gain as small as the one the paper reports.

Two details in the output files:

- Stored log-probabilities are rounded to 4 decimals. For `damp_6_18_k2` two questions have an
  exact tie after rounding, and one of them changes outcome between the two scorers. That is why
  `score_perm_out.txt` shows −13.8 where `score_out.txt` shows −13.7.
- For `skip_10_14` the most likely next token was not a letter at all on 1,158 of 1,221 questions
  (33 for `rep_10_14_k2`, 2 for `damp_6_18_k3`, 0 elsewhere). Scoring still forces a choice among A–E.

## What I got wrong along the way

After the first run I concluded that damped looping "makes the model answer worse". The rotation
run showed that reading was mostly wrong, and I withdrew it. I then wrote that damping "did not
damage the model's judgement of content". The voting check showed that was too strong, and I
softened it to the wording above. The pre-registered verdicts and numbers are unchanged in the
output files.

One sentence in the frozen `PREREG_perm.md` is also inaccurate, and I have left it as written. It
says the damped models shifted heavily toward "A". That holds for the 6–17 configs only;
`damp_10_14_k2` shifted toward "B" (the counts are in the first results section).

## Files

| file | purpose |
|---|---|
| `PREREG.md`, `PREREG_perm.md` | pre-registrations (written in Traditional Chinese), frozen before the corresponding results |
| `acc_eval.py`, `acc_perm.py` | runners (original order; rotations) |
| `identity_check.py` | checks that damping with K=1 reproduces the unmodified model |
| `score.py`, `score_perm.py` | pre-registered scorers; `score_perm.py --selftest` runs its negative controls |
| `majority_vote.py` | post-hoc sensitivity check (plurality vote) |
| `letter_counts.py` | prints the letter counts quoted above |
| `position_breakdown.py` | post-hoc accuracy per rotation and by position of the correct answer |
| `eval_validation.jsonl` | per-question log-probabilities, original order, all six configs |
| `perm.jsonl` | the same for shifts 1–4, three configs (`base`, `damp_10_14_k2`, `damp_6_18_k2`) |
| `repro0.jsonl` | first 20 questions re-run at shift 0 with the rotation runner, to check it reproduces the first run |
| `pilot_train.jsonl` | 30-question pilot on the training split, used for timing and the power estimate |
| `score_out.txt`, `score_perm_out.txt`, `majority_vote_out.txt`, `letter_counts_out.txt`, `position_breakdown_out.txt`, `identity_check_out.txt` | script outputs |

This repository is a fresh export, so its git history does not prove the freeze order. The files as
frozen have these MD5 sums: `PREREG.md` 6c21132ac41608825c9885781b65de4e, `PREREG_perm.md`
c9f62c72b2f75005474218160bdf8813, `score.py` dc208e48b76d0c13b1ade4eaaed59261, `score_perm.py`
3f5dfa2732c4fcaf1554b2d7c5fd4d7c.

## Reproduce

Scoring from the stored log-probabilities takes seconds and needs only Python 3:

```
python3 score.py eval_validation.jsonl 1221
python3 score_perm.py eval_validation.jsonl perm.jsonl repro0.jsonl 1221
python3 score_perm.py --selftest
python3 majority_vote.py eval_validation.jsonl perm.jsonl
python3 letter_counts.py eval_validation.jsonl perm.jsonl
python3 position_breakdown.py eval_validation.jsonl perm.jsonl
```

Re-running inference needs `torch`, `transformers` (I used 2.10.0 and 5.4.0), `pandas` and the CommonsenseQA validation parquet
from `tau/commonsense_qa`. The runners set `HF_HUB_OFFLINE=1`, so download the model first. They also
assert `MKL_ENABLE_INSTRUCTIONS=AVX`, a workaround for the old CPU this ran on (i5-3210M, no AVX2);
remove that assert on other machines.

```
MKL_ENABLE_INSTRUCTIONS=AVX python3 acc_eval.py validation.parquet eval_validation.jsonl
MKL_ENABLE_INSTRUCTIONS=AVX python3 acc_perm.py validation.parquet perm.jsonl 1,2,3,4
```

On that CPU the original run took roughly 6 hours and the rotations roughly 12.

## Notes

I ran the experiments and wrote this up with an AI coding assistant (Claude Code). Separate AI
agents recomputed the numbers to check for mistakes, and I had a different model (Codex) review
the text. Dataset: CommonsenseQA (`tau/commonsense_qa` on
Hugging Face). Code in this repository is released under the MIT licence.
