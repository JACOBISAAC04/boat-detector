# Five failures on the Split B test

These come from the final model, `yolo11n-boat-modd2-coco` 2.0.0, at confidence 0.10 and NMS 0.30. The model was already frozen, so the checks below only explain what went wrong. Nothing was changed because of them. The numbers are in `failure_checks.json` and `miss_check.json`. Dataset frames don't belong in a public repo, so each heading names the frame, and the images are shown in the walkthrough video.

## 1. A wooden post right in front of the boat is missed
`kope75-00-00062200-00062500/00062392L.jpg`

This is the failure that worries me most. There's a wooden post straight ahead, 511 px tall, and the model sees nothing at all, not even a weak guess. It misses all 34 of the large obstacles (over 32 px) in this sequence.

The training data explains it. Posts do show up in the training images, but nobody labelled them, so the model was taught to ignore them. Of the 43 tall, narrow boxes it trained on, none is a post. Model A trained on other frames from this same sequence, and it finds 6 of 7 of these large obstacles.

**What I'd do:** label the posts we already have, add more kinds of posts, and train again.

## 2. A low grey boat is missed again and again
`kope75-00-00021500-00022160/00022060L.jpg`

One grey boat stays in view for a long time and gets missed in 75 frames. That's 75 of all 96 misses at 16-32 px, from a single boat.

The obvious guess was that it blends into the background. The measurements say it doesn't: it stands out slightly more than the obstacles of that size we do find (13.2 against 11.5). What's different is that the boat looks flat. Its brightness varies only about half as much inside the box (13 against 24). With that contrast doubled, the model finds it in 78 of 108 frames instead of 33. Shown at full size, it finds it in 102.

**What I'd do:** cut the frame into full-size tiles, which costs more time per frame, and train with stronger contrast changes.

## 3. A tiny object on the horizon is missed
`kope71-01-00011800-00012000/00011836L.jpg`

By the time the model sees this object, it's only about 6x8 px, and it scores 0.008.

Size is only part of the story. Even a full-size crop scores 0.085, still just under the 0.10 limit, and moving the crop slightly finds it in 1 of 5 tries. Across the whole sequence, though, full-size crops find 17 of 23 obstacles, and the normal frame finds none. Zooming in further doesn't help: that drops to 6 of 23.

**What I'd do:** run a strip of full-size tiles along the horizon, and check how many extra false alarms that brings.

## 4. A reflection is reported as an obstacle
`kope75-00-00021500-00022160/00021812L.jpg`

The model puts a box (score 0.44) on a dark patch of water. It's really the reflection of a person standing on the pier just above.

This one was easy to test. Paint over the reflection and the box disappears; paint over the person and it stays. The same reflection sets off a false alarm in 4 frames.

**What I'd do:** add training images with reflections and no box, and only raise an alarm when a box stays for several frames.

## 5. One box around the whole frame
`kope71-01-00011520-00011800/00011608L.jpg`

Here the model draws a box around the entire picture, with a score of 0.29. The camera is leaning, so the horizon is tilted by 12 degrees.

Levelling the image makes the box go away, both here and in the only other test frame that has one (7 degrees). But two more frames in this sequence tilt by 8 and 10 degrees and are fine, so tilt can't be the whole reason.

**What I'd do:** train with rotated images, or level the frame using the boat's motion sensor. As a quick guard, throw away any box that covers almost the whole frame.

## One caution about the crops
The crops in 2 and 3 were centred on objects we already knew were there. A real system can't do that, so tiles would do somewhat worse than these numbers.

## Not every "false alarm" is wrong
In `kope75-00-00013780-00014195/00013780L.jpg` the model found a real motorboat that nobody had labelled. It still counts as a false alarm, so the true number is a little lower than 79.
