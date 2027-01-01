# What stops automatic posting until the last rendered Reel (2027-02-28)

Checked 2027-01-01. Tick a line when it is done; delete this file when all are.
`uv run python -m tools.drive_queue status --days 60` shows the live state.

Ready without doing anything: every day to 2027-01-22.

## 1. Approve six finished Reels (owner)
Rendered with sound on 2026-12-29, match their scripts, pass `check_reel`. Only the owner's OK is missing.
- [x] 01-23 An AI Learned to Add With Five Clocks: `outputs/20270113/20270113.mp4`
- [x] 02-02 Five Cells, 1,103 Generations of Chaos: `outputs/20270120/20270120.mp4`
- [x] 02-10 An AI Beat a 56-Year-Old Record by One Multiplication: `outputs/20270125/20270125.mp4`
- [x] 02-13 The Mirror Apollo 11 Left on the Moon: `outputs/20270127/20270127.mp4`
- [x] 02-17 Can You Hear the Shape of a Drum?: `outputs/20270130/20270130.mp4`
- [x] 02-28 This AI Image Starts as Pure Noise: `outputs/20270206/20270206.mp4`

## 2. Queue them (Claude, after 1)
- [x] Rows to `music ok`, `drive_queue add`, commit, push, check they are online
- [ ] Then remove their folders from `outputs/` (ask first)

## 3. Keep the Instagram token alive (Claude, with the owner's OK)
It lasts 60 days and its last renewal is unknown. If it expires, every post fails.
- [ ] `uv run python -m tools.post_reel --refresh-token`
- [ ] Update the `IG_ACCESS_TOKEN` secret on GitHub
- [ ] Note the new expiry date here, and renew again before it

## 4. Fill seven empty 3D slots
No video exists for these days, so nothing would post.
- [ ] 02-09
- [ ] 02-12
- [ ] 02-14 Liquid Heart (Valentine's Day)
- [ ] 02-18
- [ ] 02-21
- [ ] 02-24
- [ ] 02-27

For each: idea, look frames, owner's OK, full render, ambient music, owner's choice, queue.
Without new videos: move the finished Reels up to close the gaps, so posting runs without a break to 02-21.

## 5. Settle one licence question (owner)
- [ ] 01-28 You Can Fly Inside This Equation: its core formula follows a 2013 example by Inigo Quilez; an
      online copy of it is marked non-commercial. Keep with credit, ask him, or swap the Reel.
