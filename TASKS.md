# What is left for posting every day until 2027-02-28

Posting is one manual run a day: "Run workflow" on GitHub's Actions page, or `gh workflow run post_reel.yml`.

Updated 2027-01-01 17:00. `uv run python -m tools.drive_queue status --days 60` shows the live state.
Ready: every day to 02-28 except the 3D slots below and whatever that command lists.

## 1. Finish the February 3D Reels
The owner approved all seven ideas and left the music to Claude: build, check, queue, no further OK needed.
- [x] 02-21 `0221_lotus.py`: queued in Drive
- [x] 02-09 `0209_fourth.py`: queued in Drive
- [x] 02-12 `0212_blackhole.py`: queued in Drive
- [x] 02-14 `0214_heart.py`: queued in Drive
- [x] 02-18 `0218_shells.py`: queued in Drive
- [x] 02-24 `0224_paper.py`: queued in Drive
- [x] 02-27 `0227_pipe.py`: queued in Drive

For each (scripts may be half done; looks in `lab/2027/looks_0209_0227.py`, guide in `docs/3D_ART_GUIDE.md`):
1. `uv run python main.py lab.2027.<name>` if `outputs/2027<name>/` has no finished video with sound
2. `uv run python -m tools.check_reel <date>` must pass; look at the check sheet and full-size frames
3. Row to `music ok`, `uv run python -m tools.drive_queue add <date>`, commit, push
4. Confirm `drive_queue status` says ready

## 2. Keep the Instagram token alive
Renewed 2027-01-01, on this PC and as the `IG_ACCESS_TOKEN` GitHub secret. **Expires about 2027-03-02.**
- [ ] Renew again around 2027-02-20: `uv run python -m tools.post_reel --refresh-token`, then
      `gh secret set --env-file .env`

## 3. Licence question (owner)
- [ ] 01-28 You Can Fly Inside This Equation follows a 2013 Inigo Quilez example; an online copy of it is
      marked non-commercial. Keep with credit, ask him, or swap the Reel. Queued for now.
