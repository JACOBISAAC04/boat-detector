# Five failures on the Split B test

Model `yolo11n-boat-modd2-coco` 2.0.0, confidence 0.10, NMS 0.30. The numbers are in `failure_checks.json`. These checks only explain the frozen model, and nothing was changed because of them. There are no pictures here because MODD2 states no licence. Each heading names the frame.

## 1. A wooden post right in front of the boat is missed
`kope75-00-00062200-00062500/00062392L.jpg`
- **What happened:** a post 511 px tall gets no box, not even a weak one. All 34 obstacles over 32 px in this sequence are missed.
- **Cause (supported):** none of the 43 tall, narrow boxes in the MODD2 training part is a post. Posts do appear there, but without a box, so training taught the model to ignore them. Model A, which trained on other frames of this sequence, finds 6 of 7 of these large obstacles.
- **What I'd do:** label the posts in the training frames, add more kinds of posts, and train again.

## 2. A low grey boat is missed again and again
`kope75-00-00021500-00022160/00022060L.jpg`
- **What happened:** this one boat causes 75 of the 96 misses at 16-32 px.
- **Cause (our first idea was wrong):** it does not blend in. Its colour differs from the background slightly more than for the obstacles we do find (13.2 when missed, against 11.5). But it looks flat: its brightness varies only half as much inside the box (13 against 24). Doubling that raises the count from 33 to 78 of 108, and showing it at full size to 102.
- **What I'd do:** run the model on full-size tiles, which costs more time per frame, and train with stronger contrast changes.

## 3. A tiny object on the horizon is missed
`kope71-01-00011800-00012000/00011836L.jpg`
- **What happened:** it is 13x16 px in the frame and only 6x8 px once the frame is shrunk to 640 px. Its score is 0.008.
- **Cause (partly supported):** size matters, but is not everything. A full-size crop raises the score to 0.085, still under 0.10, and moving the crop a little finds it in 1 of 5 tries. Over the whole sequence, full-size crops find 17 of 23 obstacles, against 0 of 23 now. Enlarging further makes it worse (6 of 23).
- **What I'd do:** run a strip of full-size tiles along the horizon, and check the extra false alarms.

## 4. A reflection is reported as an obstacle
`kope75-00-00021500-00022160/00021812L.jpg`
- **What happened:** a box with score 0.44 on dark water.
- **Cause (supported):** it is the reflection of the person standing on the pier, directly above it. Painting over the reflection removes the box, painting over the person does not. The same reflection causes a false alarm in 4 frames.
- **What I'd do:** add training frames with reflections and no box, and only raise an alarm when a box stays for several frames.

## 5. One box around the whole frame
`kope71-01-00011520-00011800/00011608L.jpg`
- **What happened:** a box around everything, with score 0.29, while the horizon is tilted by 12 degrees.
- **Cause (supported, but not the only one):** levelling the horizon removes the box, here and in the only other test frame that has one (7 degrees). Two other frames in this sequence are tilted by 8 and 10 degrees and get no such box, so tilt alone is not enough.
- **What I'd do:** train with rotated pictures, or level the frame with the boat's motion sensor. As a quick guard, drop boxes that cover almost the whole frame.

## Not every "false alarm" is wrong
In `kope75-00-00013780-00014195/00013780L.jpg` the model found a real motorboat that has no label. It counts as a false alarm, so the real number is a little lower than 79.
