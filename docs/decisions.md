# Decisions

Each entry: the decision, the reason, and what it costs.

## 2026-12-22: Train on Google Colab, run everything else locally
- **Reason:** `nvidia-smi` is not available on the laptop (Intel Core Ultra 7 155H), so there is no usable NVIDIA GPU.
- **Cost:** Colab sessions can disconnect, so checkpoints must go to Google Drive, and the data must be downloaded there again.

## 2026-12-22: Build the export and product before the data arrives
- **Reason:** the MODD server is down from two networks. Letterbox, `detector/` and the service don't need the dataset, so stock COCO YOLO11n stands in for our model.
- **Cost:** we build before looking at the data, so some choices may need redoing, and the model must be swapped and the parity test rerun later. Copies from other sources were ruled out because we can't confirm they match the original.

## 2026-12-22: Export to ONNX inside a Linux container
- **Reason:** Windows Smart App Control blocks a file in the `onnx` package on the laptop. We left that protection on and used Docker instead. ONNX Runtime itself is not blocked.
- **Cost:** an extra image that took about 9 minutes to build the first time. An export then takes seconds.

## 2026-12-22: Submit by 24 Dec, 11 PM IST
- **Reason:** Jacob's own target, to leave time to study before the review call. (Corrected on 23 Dec: this entry first said Jacob was not free on 25 or 26 Dec.)
- **Changed on 2026-12-23:** see "Submit by 26 Dec, 8 PM IST" below.
- **Cost:** two days less than RSKD allows, so each training run is kept under 1 hour and extras the brief doesn't ask for are cut.

## 2026-12-22: Write our own preprocessing, NMS and drawing in `detector/`
- **Reason:** evaluation and the API share one code path, and the service needs neither PyTorch nor Ultralytics.
- **Cost:** more code to test than using Ultralytics' built-in pipeline. The default confidence (0.25) and NMS limit (0.7) are starting values, not yet tuned on validation data.

## 2026-12-22: Return the annotated image and clip inside the JSON
- **Reason:** one request gives one complete answer, and the server keeps no result files that would need cleaning up.
- **Cost:** packing a file as text (base64) makes it about a third bigger, and the whole upload and result sit in memory. That is acceptable for 20-second clips.

## 2026-12-22: One image decoder (Pillow), in `detector/images.py`
- **Reason:** it rejects damaged files and applies phone rotation. Evaluation will use the same function, so it sees the same pixels as the API.
- **Cost:** one more dependency. Training with Ultralytics uses OpenCV to read images, so pixels there may differ very slightly.

## 2026-12-22: Model settings live in `models/model.json`
- **Reason:** swapping the placeholder for our trained model means changing one small file, not code.
- **Cost:** the file must be kept in step with the `.onnx` file by hand.

## 2026-12-22: Limits on uploads
- **Decision:** images up to 25 MB and 64 megapixels. Clips up to 200 MB, 20 s (with 0.25 s to spare), 1,250 frames and 4K.
- **Reason:** the brief sets 20 s. The other limits stop one upload from using all the memory or time.
- **Cost:** slow-motion clips (120 or 240 frames per second) near 20 s are refused.

## 2026-12-22: The gateway serves the web page itself
- **Reason:** the page is three static files, and nginx is good at serving those. Two containers instead of three.
- **Cost:** changing the page means rebuilding the gateway image.

## 2026-12-22: The page draws the boxes, not the server
- **Decision:** the page asks once for every box above 0.05, then the slider filters them in the browser. For clips it asks with `draw=false`, so the video comes back without painted boxes.
- **Reason:** the slider answers at once, with no new request.
- **Cost:** boxes under 0.05 can't be shown, the drawing code exists twice (Python and JavaScript), and full-screen video is turned off because the boxes would not follow it.

## 2026-12-22: Port 8080, changeable with `BOAT_PORT`
- **Reason:** another program may already use 8080, as on Jacob's laptop.
- **Cost:** none for normal use.

## 2026-12-22: Memory limits of 3 GB (service) and 256 MB (gateway)
- **Reason:** it must run on an 8 GB laptop. The peak we saw was 1.76 GB, with a 63-megapixel image and a 176 MB clip sent one after the other.
- **Cost:** several very large uploads at the same moment could reach the limit. Docker would then restart the service.

## 2026-12-22: Downloads from the page use the server's default confidence
- **Decision:** the annotated image or video is requested again without a confidence value when the button is pressed. The JSON download is filtered in the page at the same default (0.25).
- **Reason:** the download is exactly what the API returns, and someone who never downloads a clip doesn't wait for a second version.
- **Cost:** downloading an annotated clip takes about as long as the first run, and the download doesn't follow the slider. The page says both.

## 2026-12-22: Known issue: the 0.7 NMS limit leaves duplicate boxes
- **Seen:** on `samples/harbour_ships.mp4`, frame 5 (counting from 0) has two boxes on the small boat, with IoU 0.692. That is just under the 0.7 limit, so NMS keeps both. This is with the placeholder model.
- **Decision:** leave 0.7 for now. Tune the NMS limit and the confidence on **Split B validation only**, never on this clip.
- **Changed on 2026-12-23:** the limit is now 0.50, see "NMS limit 0.50 and confidence 0.15" below.
- **Reason:** one clip without labels can't show whether a lower limit also removes real boats that are close together. Tuning on a demo clip would only make the demo look better.
- **Cost:** until then, some boats are counted twice.

## 2026-12-22: The web page is served from the folder on disk
- **Problem:** after `docker compose up --build -d`, the page was still the old one. Docker's build log shows that build started at 16:01:29. The new web files were saved at 16:01:48, so it packed the old ones. Nothing was rebuilt again until the `--no-cache` build at 16:11:50. We could not make Docker's cache serve an old page in five tries.
- **Decision:** the gateway reads `web/` straight from the folder, so an old copy inside an image no longer matters.
- **Cost:** the gateway needs the repo folder next to it. A copy is still baked into the image for use without the folder.

## 2026-12-22: Guesses about MODD's gt.mat, to check when the data arrives
We have not seen a real file. The brief only says that boxes are in `largeobjects` and `smallobjects`, as x1, y1, x2, y2.
- **Layout:** one entry per frame, at the top level or inside a struct. The parser stops and describes the file if it finds anything else.
- **Order:** entry 1 belongs to the first image when names are sorted by number. A different *count* stops the script. A shifted *order* does not: only looking at the 20 pictures can show it.
- **Pixels counted from 1, last pixel included** (MATLAB's habit). `results/data/summary.json` shows the smallest and largest values. If any are 0, use `--coordinates zero`.
- **Corners, not x, y, width, height.** The script stops if over 10% of boxes have the second corner before the first.
- **A frame with no entry means "no obstacle"**, not "not labelled".
- **Cost:** a wrong guess here would hurt every later number, so nothing is trained before the pictures are checked by eye.

## 2026-12-22: How we score and tune
- **mAP50** comes from pycocotools, on every row, with confidence 0.001. PyTorch and ONNX models go through the same letterbox, NMS and scoring, so only the model run differs.
- **NMS limit:** the best mAP50 on Split B validation. **Default confidence:** the best F1 there, which balances missed obstacles against false alarms.
- **Cost:** F1 treats a miss and a false alarm as equally bad. For a boat a miss is worse, so `tune.py` prints recall and false alarms for every confidence, and we may choose a lower one on purpose.
- **"Large" and "small"** follow MODD: crossing the water's edge, or fully below it. It is not about size in pixels.

## 2026-12-22: Training settings, before seeing any data
- YOLO11n, 640 px, 60 epochs, batch 16, AdamW at 0.002, seed 0, no early stop, left-right flip only. The same for A and B.
- **Reason:** starting values for a small pretrained model. The 2-epoch smoke test checks that a run fits in 1 hour.
- **Cost:** not tuned yet. Any change must be judged on Split B validation and then used for both.
- **Changed on 2026-12-23:** 40 epochs, see below. For MODD2 the input size is chosen on validation.

## 2026-12-23: Submit by 26 Dec, 8 PM IST
- **Reason:** Jacob is free on 25 and 26 Dec after all, and MODD has not arrived. The form closes at 11:59 PM, so four hours are left for problems.
- **Cost:** less time to study than the first plan gave.

## 2026-12-23: MODD2 is prepared as a fallback
- **Decision:** if MODD v1 has not arrived by 24 Dec, 2 PM, we train on MODD2. This replaces the earlier "no MODD2" rule.
- **Reason:** the MODD v1 server has been down since at least 22 Dec and RSKD has not sent a copy. MODD2 comes from the same research group, from its own server, and its frames are also filmed from a small unmanned boat with boxes for large and small obstacles.
- **Cost:** it is not the dataset the brief names, so our numbers can't be compared with other MODD results. We must say MODD2 everywhere and explain why. Its frames are twice as wide (1278x958), so they lose detail at the model's 640 px input.
- **Terms:** the source page states a licence (CC BY 4.0) for its MaSTr1325 dataset, but none for MODD2. So no MODD2 frame goes in the repo.

## 2026-12-23: Download only part of MODD2
- **Decision:** read the zip's index over the network, then fetch every 4th labelled left-camera frame: 2,939 of 11,703. The full video zip is 6.07 GB.
- **Reason:** we only train on every 4th frame anyway, and the right camera shows the same scene.
- **Cost:** changing "every 4th" later needs another download.

## 2026-12-23: How MODD2 labels are read
Checked on all 11,703 label files, and against the authors' MATLAB code (github.com/bborja/modd).
- **Format:** one file per frame. Boxes are x, y, width, height, counted from 1, not corners as in MODD v1. Read as corners, almost every box would be upside down.
- **Large or small is not stored.** As in the authors' code, a box is large if any part of it is above the drawn water line, otherwise small. 510 files have missing points in that line, and we skip those points as they do.
- **Fixed:** 48 boxes listed twice were dropped, and 30 were cut at the image edge. These counts are for all frames.
- **Kept on purpose:** boxes under 5x5 px (28 in our sample). The authors ignore those when scoring. We keep them, so our recall is a little stricter than theirs.
- **Cost:** our scoring also differs from the MODD2 paper in other ways (overlap 0.5, theirs 0.15), so the numbers must not be compared.

## 2026-12-23: Split B for MODD2 (proposed by Claude, approved by Jacob, frozen)
- **Frozen before any training or test score.** The lists are in `splits/modd2/`. They must not change after we see scores.
- **Train:** kope67 and kope81, 1,944 frames (66%). **Val:** kope82, 324 (11%). **Test:** kope71 and kope75, 671 (23%), with 566 large and 88 small obstacles in 9 sequences.
- **Reason:** names starting with the same kopeNN are one recording, so whole recordings stay together. There are only five, so 70/15/15 can't be hit exactly. Test has two kinds of light: low sun with glitter, and overcast. Three of its sequences (348 frames) were filmed about 1.6 km from every other sequence that has GPS.
- **Cost:** the place rule can't be kept completely. GPS and the pictures show the same harbour in kope71, kope81, kope82 and one kope75 sequence, and probably the first kope67 one. If all of those had to stay together, all five recordings would end up in one part. So 323 test frames show a harbour that training has seen, on another day. We always report the two groups separately: `new_place` (348 frames) and `harbour_seen_in_training` (323). They are named in `splits/modd2/split_b_config.json`.
- **Other option:** val kope75 and test kope71 + kope82 is closer to 70/15/15 (66/14/20) and has more small obstacles (142), but every test frame is then in the harbour that training has seen.
- **Not tested:** kope67 and kope71 have no GPS, so their place was judged by eye.

## 2026-12-23: Odd things in MODD2
- **Moored boats and piers usually have no box** (for example the yachts in kope81-00-00000560-00001080 and kope75-00-00062200-00062500). A model that finds a moored yacht gets a false alarm. This counts against the COCO baseline most, because it knows boats well.
- **Many obstacles are tiny.** In our sample the median box is 17 px (side of a square with the same area). Shrunk to 640 px, 79% of small and 34% of large obstacles are under 8 px.
- **"Large" and "small" are not about size.** They say if a box crosses the water line. A 5x9 px box can be large and a 58x84 px box small.
- **The same type of green buoy is in train (kope81), val (kope82) and test (kope71).** Finding it in the test set partly shows memory, not only skill.
- **Part of our own boat is visible** at the bottom of the kope81 frames (a metal tube). It has no box. All of kope81 is in training, so the model sees it as background.
- **Something is stuck at one place in all four kope75 sequences:** a blurry spot at the bottom, probably dirt or a drop on the lens. kope75 is in the test set, so it could cause false alarms there.
- **One sequence has no obstacles at all** (kope75-00-00037550-00037860, 78 frames in our sample). It is in the proposed test set and can only show false alarms.
- **Obstacles are uneven:** kope67 has 42% of the frames but 71% of the boxes.
- **Two sequences are one continuous video:** kope67-00-00061851-00062671 ends on the frame where the next one starts.

## 2026-12-23: What we report for MODD2, besides mAP50
All of this was fixed before any training. mAP50 stays the main score.
- **Recall by real size.** The size is the side of a square with the same area, after the frame is shrunk to the model's input: under 8, 8-16, 16-32 and over 32 px. Reason: large/small does not mean size here.
- **False alarms above the water line, counted separately.** A false alarm belongs there if more than half of its box is above the drawn line. They are still counted in the total and still lower mAP50.
- **Why half:** the line runs along the hulls of moored boats, so their boxes reach a little below it. We tried the stock COCO model on 128 training frames: 109 of its 113 false alarms had more than half above the line, but only 42 had 99% or more. No test frame was used to pick this rule.
- **Cost:** a real false alarm on land or in the sky also lands in this group. The count shows how many false alarms *may* be moored boats, not how many are.

## 2026-12-23: Input size is chosen on validation (MODD2 only)
- **Decision:** train Split B at 640 and 960 px, compare them on kope82 only, weigh mAP50 against CPU time, and use that size for both A and B.
- **Reason:** MODD2 frames are 1278 px wide and many obstacles are tiny, but 960 px has 2.25 times the pixels of 640.
- **Cost:** one extra training run. Validation is one recording with 308 obstacles, 69 of them small, so a small difference may be noise. `compare_sizes.py` prints both sequences and the number of obstacles found, to judge that. The same obstacles are grouped at 640 px for both models, or the groups could not be compared.
- **Results:** see "640 or 960 px: the validation results" below.
- **Choice:** 640 px, made by Jacob on 23 Dec before any test score. See "Input size is 640 px" below.

## 2026-12-23: Score PyTorch models in a Linux container
- **Reason:** Windows Smart App Control started blocking PyTorch on the laptop on 23 Dec. It worked on 22 Dec. We leave that protection on. Only `.pt` files need PyTorch, ONNX models still run on Windows.
- **Cost:** speeds in the container and on Windows can't be compared, so all four table rows must be timed in the same place.

## 2026-12-23: 40 epochs instead of 60, for every run
- **Decision:** `EPOCHS = 40` for Split B at 640 px, Split B at 960 px, and Split A.
- **Reason:** the smoke test on a Colab T4 took 62.7 s per epoch at 960 px. 60 epochs would take about 63 minutes, over our 1-hour limit. 40 take about 42 minutes. The choice was made on time alone, before any full run and before any test score. The 2-epoch smoke test also prints validation scores, but they were not the reason.
- **Same for every run:** otherwise a difference between 640 and 960, or between A and B, could come from the number of epochs.
- **Cost:** the models may not be fully trained, and the 640 px run is shortened too, although it may not need it. If validation mAP50 is still rising at epoch 40, we say so.

## 2026-12-23: 640 or 960 px: the validation results
Validation only (kope82, 324 frames, 308 obstacles). From `results/modd2/compare_sizes.json` and `training/train_modd2_split_b.ipynb`. The test set was not used.

| Input | mAP50 | Found / false alarms at confidence 0.25 | ms per frame | ms, 1 thread | CPU seconds per frame, 1 thread |
|---|---|---|---|---|---|
| 640 | 0.719 | 200 / 57 | 28 | 85 | 0.084 |
| 960 | 0.722 | 175 / 28 | 62 | 203 | 0.205 |

- **The counts at 0.25 are not a fair comparison,** because the same confidence makes the 640 model less strict. At a similar number of false alarms they find the same: 174 found with 27 false alarms (640 at 0.4) against 175 with 28 (960 at 0.25).
- **Training was noisy.** Validation mAP50 jumped by up to 0.37 from one epoch to the next. The best epoch was 23 at 640 px (0.729) and 17 at 960 px (0.735), so neither had its best at epoch 40. The average still crept up from epochs 21-30 to 31-40: 0.597 to 0.626 at 640 px, 0.615 to 0.651 at 960 px.
- **The saved weights are the best epoch by Ultralytics' own measure, which is not mAP50 alone.** At 640 px that is epoch 23, a lucky-looking peak. At 960 px its final score matches epoch 40, not 17. Both validation scores are therefore a little flattering. The 31-40 averages favour 960 by 0.025, the saved models by only 0.002.
- **First timing thrown away:** it said 960 px was faster than 640 px, probably because the laptop was busy. The script now lets the models take turns for three rounds and uses the middle one.

## 2026-12-23: Input size is 640 px, for Split B and Split A (chosen by Jacob)
- **Reason:** mAP50 is a tie on kope82 (0.719 and 0.722), and 960 px costs about 2.3 times the CPU time per frame.
- **The case against it:** 960 px averaged 0.025 higher validation mAP50 over the last 10 epochs, and the 640 px model's best epoch (23) may be a lucky peak.
- **Cost:** if 960 px really is a little better, we gave that up for speed. Validation is one recording, so we can't tell.
- **Used for both splits,** so A and B still differ only in how the frames were divided. Chosen before any test score.
- **Checked afterwards:** the two sizes were compared at NMS limit 0.70. With the best limit for each, mAP50 is 0.740 at 640 px and 0.747 at 960 px, still close. The 960 px number is from a one-off check on kope82, not saved in `results/`.

## 2026-12-23: NMS limit and default confidence: the options
640 px Split B model, kope82 only, 308 obstacles in 324 frames. From `results/modd2/tune.json` and `tune_nms_0.50.json`.

| NMS limit | Confidence | Found | Missed | False alarms | Of those, on water |
|---|---|---|---|---|---|
| 0.60 | 0.25 | 199 | 109 | 39 | 12 |
| 0.60 | 0.15 | 216 | 92 | 74 | 19 |
| 0.50 | 0.25 | 198 | 110 | 32 | 7 |
| 0.50 | 0.15 | 215 | 93 | 64 | 14 |
| 0.50 | 0.10 | 218 | 90 | 98 | 21 |

- **What our rules give:** best mAP50 is limit 0.60 (0.740), best F1 is confidence 0.25. Limit 0.50 has mAP50 0.735, and F1 is almost flat from 0.15 to 0.30.
- **Claude suggests 0.50 and 0.15.** The stricter limit removes repeated boxes and loses one obstacle. Going from 0.25 to 0.15 finds 17 more obstacles for 32 more false alarms, 7 of them on water. Going on to 0.10 finds 3 more for 34 more.
- **Cost:** about 0.005 mAP50 on validation, more false alarms on screen, and two real obstacles close together are more easily merged into one box.
- **The NMS limit is shared by all four table rows.** The confidence does not change mAP50, only the counts and the product.
- **Choice:** 0.50 and 0.15, see below.

## 2026-12-23: NMS limit 0.50 and confidence 0.15 (chosen by Jacob)
- **Reason:** on a boat with no crew, a missed obstacle can mean a collision, while a false alarm costs a slowdown. Compared with the script's pick (0.60 and 0.25), this misses 16 fewer obstacles (93, not 109) for 25 more false alarms (64, not 39), 2 of them on water.
- **Cost:** about 0.005 validation mAP50 (0.735, not 0.740), and boats close together may merge into one box.
- **This changes our earlier rule** ("best mAP50, best F1"), on purpose. Chosen on kope82 only, before any test score.
- **NMS 0.50 is used for all four rows of the results table,** so they are compared the same way. Every script and the API read it from `models/model.json`, where it is now set.
- **Confidence 0.15 goes into `models/model.json` together with the trained model,** because it was tuned for that model. The placeholder keeps 0.25. It doesn't affect mAP50.
- **Only for MODD2:** if we switch to MODD v1, both must be tuned again on its validation set.

## 2026-12-24: Train Split A on Kaggle instead of Colab
- **Decision:** `training/train_kaggle.ipynb` trains only MODD2 Split A at 640 px on a Kaggle T4. Split B stays the Colab run.
- **Reason:** Colab's free GPU limit was still used up on the morning of 24 Dec, and we need Split A today.
- **Kept the same as Split B:** 40 epochs, batch 16, seed 0, AdamW at 0.002, all other settings, ultralytics 8.4.253 and the GPU type (the notebook stops if either of the last two differs).
- **Cost:** A and B were trained on two services. The PyTorch version may differ (Split B used 2.14.1+cu130), and so may other packages. The same seed then doesn't give identical steps, so a small part of the gap between A and B could come from that, not from the split. The notebook saves the versions in a file, and the README must say so.
- **Cost:** no continuing after a cut. A stopped run starts again from zero.
- **MODD2 states no licence,** so the Kaggle dataset and notebook stay private, and training pictures that show frames are deleted from the output.

## 2026-12-24: The export check has one limit for boxes and one for scores
- **Problem:** in a rehearsal, the export of a barely trained model failed the check with a difference of 0.013 to 0.015, over the single limit of 0.01.
- **What we measured:** the difference was only in the boxes (0.013 px on values near 690). Scores differed by about 0.00001. PyTorch differs from itself by more (0.018 px) when its layers are merged for speed. So it is rounding, not a broken export.
- **Decision:** at most 0.1 px for boxes and 0.001 for scores. The score limit is ten times stricter than before.
- **Cost:** box differences between 0.01 and 0.1 px no longer stop the export. That is far too small to change a match at overlap 0.5, and we still score the ONNX model separately.

## 2026-12-24: Split A is trained: what differs from Split B
- **Split A:** Kaggle, Tesla T4, torch 2.11.0+cu130, Python 3.13.16. **Split B:** Colab, Tesla T4, torch 2.14.1+cu130, Python 3.13.18. Both used ultralytics 8.4.253.
- **Settings:** all 116 training settings compared by code. Only the paths, the run name and the split's file list differ.
- **Cost:** the older PyTorch means the same seed doesn't give identical steps, so a small part of the A and B gap could come from that. The README must say so.
- **Split A validation:** best mAP50 0.843, epoch 38 of 40 (`results/modd2/boat_modd2_split_a_640_results.csv`). This is Ultralytics' own number, on Split A's own validation frames. It is not a test score and can't be compared with Split B's.

## 2026-12-24: The Split B model replaces the placeholder
- **Now in `models/model.json`:** `yolo11n-boat-modd2`, version 1.0.0, 640 px, NMS 0.50, confidence 0.15.
- **The COCO model stays in `models/`,** because it is the baseline row of the results table.
- **Cost:** the product now misses ordinary boats that the placeholder found, see the next entry.

## 2026-12-24: Problem: our model finds nothing in our two samples
- **Seen:** no boxes on `samples/fishing_boat.jpg`, and none in all 240 frames of `samples/harbour_ships.mp4`. The COCO model finds the fishing boat with a score of 0.926.
- **Not a pipeline fault:** on 21 validation frames the API and `detector/` give the same 15 boxes.
- **Not the threshold:** the highest score for any box on the photo is 0.008, and no box fits the boat. Lowering the confidence can't fix it.
- **Not only size:** we shrank the photo from 264 px to 16 px for the boat (at the model's input). Our model never found it, at any size. COCO always gave it at least 0.27.
- **Split A's model misses it too.** So the likely cause is the training data: a few MODD2 recordings from one area, with few different boats. Training on only those probably made the model forget the general boats it knew from COCO. We have not proved this.
- **From one-off checks,** not saved in `results/`. The test set was not used.
- **Options, for Jacob to decide before any test score:** keep the model and say this openly, or train A and B again with COCO's boat pictures added to both.

## 2026-12-24: MODD2 is the final dataset (decided by Jacob)
- **Reason:** the MODD v1 server never answered, and there are two days left. The download retry is stopped.
- **Approved by RSKD:** see "RSKD's answers" below.
- **Cost:** the brief names MODD. The README must say that we used MODD2, and why.

## 2026-12-24: Train A and B again with COCO boat pictures (decided by Jacob, rules fixed before training)
- **Reason:** the Split B model finds nothing in our two samples, see above. MODD2 has few different boats, and COCO has many.
- **What is added:** 1,000 random COCO train2017 photos with boats, out of 3,025 (seed 0, list in `splits/coco/train.json`), with 3,486 boats. Only "boat" boxes, as our one class. The same photos go into the TRAIN part of both A and B, so training has 2,944 pictures instead of 1,944.
- **What stays the same:** validation, test and the frozen Split B are MODD2 only. 640 px, 40 epochs, batch 16, seed 0, AdamW 0.002. A and B are trained in one Kaggle notebook, so with the same PyTorch.
- **Left out:** 62 boxes that COCO draws around a whole group of boats. Those boats then count as background, which may teach the model to ignore a few crowded boats.
- **General check:** COCO val2017 photos with boats, never used for our training. We wanted 200, but there are only 121, with 424 boats. We use all of them. We report mAP50, and recall at confidence 0.15, for the stock model, the current B model and the new B model, all at NMS 0.50. (Six group boxes are left out here too, so finding a boat in them counts as a false alarm.)
- **Rule for choosing old or new B,** on kope82 validation and the general check only, never the test set. Use the new one if both are true:
  1. its recall on the COCO photos is at least 0.10 higher (Claude's number for Jacob's "clearly more"),
  2. it loses no more than 0.02 mAP50 on kope82, both at NMS 0.50.
- **A follows B:** if the new B is used, so is the new A. If not, both old ones stay.
- **Afterwards:** tune NMS and confidence again on kope82 if the new one is used, then look at both samples.
- **Cost:** a longer training run. COCO doesn't label buoys, so buoys in its photos are taught as background, which could make our model miss some buoys. The data is now the brief's kind of dataset plus extra public data, and the README must say so.
- **Cost:** the samples started this, so they are no longer an independent check. The 121 photos are.
- **Licence:** COCO's labels are CC BY 4.0. The COCO Consortium does not own the photos: they follow the Flickr Terms of Use, and users are responsible for how they use them (https://cocodataset.org/dataset/termsofuse.htm, read on 24 Dec 2026). So no COCO photo goes in the repo, only file names and boxes.
- **Citation:** T.-Y. Lin et al., "Microsoft COCO: Common Objects in Context", ECCV 2014.
- **Before training** (`results/modd2/general_check.json`, run after the rules above were written):

| Model | COCO photos: mAP50 | Boats found | kope82: mAP50 | Obstacles found |
|---|---|---|---|---|
| Stock COCO model | 0.456 | 180 of 424 | 0.072 | 29 of 308 |
| Current B | 0.014 | 20 of 424 | 0.735 | 215 of 308 |

- **So the new B must** find at least 63 of the 424 COCO boats, and score at least 0.715 on kope82. The current model's weakness is not only about our two samples: it lost most of what the stock model knew.

## 2026-12-24: The COCO retraining passes the rule
- **Fair comparison of A and B:** all 116 training settings compared by code. Only the split's file list, the run name and the save folder differ. Same notebook, Tesla T4, torch 2.11.0+cu130 and ultralytics 8.4.253. Both trained on 1,944 MODD2 frames plus the same 1,000 COCO photos.
- **Result** (`results/modd2/general_check.json`, NMS 0.50, confidence 0.15):

| Model | COCO photos: mAP50 | Boats found | kope82: mAP50 | Obstacles found | False alarms on kope82 |
|---|---|---|---|---|---|
| Stock COCO model | 0.456 | 180 of 424 | 0.072 | 29 of 308 | 153 |
| Old B | 0.014 | 20 of 424 | 0.735 | 215 of 308 | 64 |
| New B | 0.357 | 159 of 424 | 0.732 | 203 of 308 | 61 |

- **Rule:** at least 63 boats: yes, 159. At least 0.715 on kope82: yes, 0.732. **So the new B is used, and the new A follows.** The product still runs the old one until the settings below are chosen.
- **Cost:** on kope82 the new B finds 12 fewer obstacles at the same confidence, 10 of them under 8 px at the model's input. On COCO photos it still finds fewer boats than the stock model, with more false alarms (170, stock 125).
- **Training was noisy again.** New B's best validation mAP50 is 0.718 at epoch 27 (Ultralytics' own number), but epochs 31-40 average 0.650. The old B averaged 0.626 there. New A: best 0.826 at epoch 37.
- **Not only COCO changed:** the old B used torch 2.14.1 and the new one 2.11.0, so a small part of the difference between them may come from that.

## 2026-12-24: NMS limit and confidence for the new B: the options (Jacob decides)
kope82 only, 308 obstacles in 324 frames. From `results/modd2/tune_coco_nms_0.30.json` and `tune_coco_nms_0.50.json`. Their "chosen" field is only what the script was asked to show.

| NMS limit | Confidence | mAP50 | Found | Missed | False alarms | Of those, on water |
|---|---|---|---|---|---|---|
| 0.30 | 0.20 | 0.733 | 194 | 114 | 32 | 10 |
| 0.30 | 0.15 | 0.733 | 200 | 108 | 46 | 11 |
| 0.30 | 0.10 | 0.733 | 211 | 97 | 70 | 20 |
| 0.30 | 0.05 | 0.733 | 224 | 84 | 147 | 37 |
| 0.50 | 0.15 | 0.732 | 203 | 105 | 61 | 24 |
| 0.50 | 0.10 | 0.732 | 215 | 93 | 93 | 38 |

- **The script's own pick:** 0.30 and 0.20 (best mAP50, then best F1). The mAP50 differences between limits 0.30 and 0.55 are at most 0.006, too small to mean anything on one recording.
- **Claude suggests 0.30 and 0.10.** Against today's 0.50 and 0.15 it finds 8 more obstacles for 9 more false alarms, with 4 fewer on water. Going on to 0.05 finds 13 more for 77 more false alarms.
- **Cost:** 0.30 removes a box that overlaps a better one by more than 30%, so two boats close together are more easily shown as one. On kope82 it finds 4 fewer than 0.50 at the same confidence. 0.30 is also the lowest limit we tried.
- **The limit is shared by all four table rows,** so changing it replaces the earlier 0.50 for the baseline too. That is allowed only because no test score exists yet.

## 2026-12-24: What the new B finds in our two samples
One-off checks, not saved in `results/`, and not used for the rule or the suggestion above.
- **Fishing boat photo:** found, score 0.593. The old B had nothing above 0.008, the stock model 0.926.
- **Harbour clip, NMS 0.50 and confidence 0.15:** the sailing ship has a box in all 240 frames, the small ferry in 189. In the last 20 frames the ferry has none, and it passes behind the big ship. The old B found nothing.
- **Still wrong:** sometimes a second, taller box around the ferry takes in the building behind it. At limit 0.50 and confidence 0.10 the photo also gets a second box on the same boat. At 0.30 it gets one.

## 2026-12-24: NMS limit 0.30 and confidence 0.10 for the new B (chosen by Jacob, frozen)
- **Reason:** a missed obstacle is worse than a false alarm. On kope82, compared with 0.50 and 0.15, this finds 8 more obstacles (211, not 203) for 9 more false alarms (70, not 61), with 4 fewer on water (20, not 24).
- **Cost:** boats close together may merge into one box.
- **NMS 0.30 is used for all four rows of the results table,** baseline included. This replaces the 0.50 chosen on 23 Dec. No model had been scored on the test set when it changed.
- **Sanity check on the 121 COCO photos** (one-off, not saved in `results/`): 175 of 424 boats found with 228 false alarms, against 159 and 170 at 0.50 and 0.15. Still well above the 63 the rule asked for.
- **Now in the product:** `models/model.json` has `yolo11n-boat-modd2-coco`, version 2.0.0. The major number went up because the training data changed. The old model is out of `models/` but stays in git history.
- **Frozen:** the model, both settings and the splits don't change after the first test score.

## 2026-12-24: The test scores (scored once, nothing changes after this)
Scored after the tag `model-2.0.0` was pushed. NMS 0.30, counts at confidence 0.10. From `results/modd2/eval/`, `eval_extra/`, `benchmark/` and `nearest_frames.json`.

| Model | Split | mAP50 | Found | False alarms on water / above | ms, default threads | ms, 1 thread |
|---|---|---|---|---|---|---|
| COCO baseline | B | 0.412 | 321 of 654 | 35 / 878 | 44 | 82 |
| New A | A | 0.855 | 1,189 of 1,366 | 141 / 79 | 49 | 92 |
| New B | B | 0.703 | 376 of 654 | 46 / 33 | 53 | 96 |
| New B, ONNX | B | 0.703 | 376 of 654 | 46 / 33 | 45 | 83 |
| *Extra: first A, no COCO* | A | 0.865 | 1,199 of 1,366 | 154 / 51 | | |
| *Extra: first B, no COCO* | B | 0.475 | 297 of 654 | 48 / 83 | | |

- **A against B:** 93.1% of Split A's test frames have their nearest training frame in the same sequence, with a median of 8 video frames between them. For Split B it is 0%. On the same nine sequences, A finds 120 of 123 obstacles (its test has only 139 of those frames) and B 376 of 654.
- **Not caused by obstacle size:** A's test has more tiny obstacles (646 of 1,366 under 8 px, B's 142 of 654), which makes it harder, and A still scores higher.
- **The new place is not harder here:** 0.809 there, 0.614 in the harbour that training has seen. The harbour group holds 138 of the 142 tiniest obstacles. The stock model also does much better in the new place (0.790, against 0.109), so its obstacles look easier.
- **COCO photos:** they fit with a much better B (0.475 to 0.703) and a slightly lower A (0.865 to 0.855). Not proof: the first B also used another PyTorch version, it is one run each, and we saw no such gain on validation (0.735 and 0.732).
- **Against us:** at confidence 0.10 the stock model finds 258 of 316 in the new place and ours 199. It pays with 185 false alarms there, ours has 15.
- **Speed:** all four one after another in the same Linux container on an Intel Core Ultra 7 155H, 200 frames each. The `.pt` rows run in PyTorch and the others in ONNX Runtime. Not comparable with the 28 ms measured earlier on Windows.
- **Extras used the `.onnx` files,** because the first B's `.pt` file is not on the laptop.

## 2026-12-24: Twelve failure candidates, picked for variety
- `find_failures.py` ranks misses by area, so it never lists tiny ones, although 114 of the 278 misses are under 8 px. One was added by hand (number 7).
- The list is in `results/modd2/failure_candidates.json`. The pictures stay in `data/failures/modd2/`, which git ignores.

## 2026-12-24: MODD2 frames stay out of the repo (decided by Jacob)
- **Reason:** MODD2 states no licence. RSKD later confirmed the rule, see "RSKD's answers" below.
- **Cost:** the README describes the five failures, but can't show them.

## 2026-12-24: Why the model finds fewer 16-32 px obstacles than 8-16 px ones
From `results/modd2/miss_check.json`. Diagnosis only, nothing was changed.
- **One boat causes it.** A low grey boat in `kope75-00-00021500-00022160` has 108 of the 223 labels in this group, and 75 of the 96 misses. Without it, 94 of 115 are found (82%), more than the 71% at 8-16 px.
- **First guess, wrong:** we wrote that its hull has little contrast with the background. Measured later the same day, that is not true, see "Causes of the five failures" below. The model often sees it, but with a score under 0.10.
- **Lesson:** the same object in many frames counts many times, so these percentages describe a few objects, not hundreds.

## 2026-12-24: Why 45 ms in the container and 28 ms in the size comparison
From `results/modd2/timing_check.json`. The network is the same size, so the model is not the reason.
- **Windows or container:** the 28 ms was measured directly on Windows, the 45 ms in a Linux container, which runs in a small virtual machine. In a quiet repeat, Windows took 25 ms and the container 33 ms. With 1 thread they are equal (77-78 ms), so the loss is in sharing work between threads. We think the virtual machine hides which cores are fast and which are slow, but have not proved it.
- **The laptop's state:** the same container gave 45 ms in the table run and 33 ms in the repeat. The table run came right after six minutes of heavy scoring, so heat is likely, but we did not measure it.
- **A trap we found:** Windows can slow a background program to save power. The same test then took about 350 ms. With that turned off for our own process it took 25 ms. It does not affect the container.
- **The table keeps its numbers:** all four rows ran in one go, in the same conditions.

## 2026-12-24: Input for scaling question 1
- **ONNX model, 1 thread, same container and run as the table:** median 83.3 ms, p95 89.4 ms, 0.0837 CPU seconds per frame (`results/modd2/benchmark/onnx_b.json`).
- **Cores:** 20 cameras x 10 frames = 200 frames per second. 200 x 0.0837 = 16.7, so 17 fully busy cores before any headroom.
- **Too hopeful as it is:** we timed one core working alone. With all cores busy each gets slower, and this laptop mixes fast and slow cores. Reading and decoding the video is not included.

## 2026-12-24: Causes of the five failures, checked
Jacob chose numbers 1, 6, 7, 9 and 11 of the 12 candidates. Write-up in `results/modd2/failures.md`, numbers in `failure_checks.json`.

| Failure | Idea | Verdict |
|---|---|---|
| Wooden post | not in the training labels | Supported. Posts are even visible in training without a box |
| Grey boat | blends into the background | **Not supported.** It stands out slightly more than others, but looks flat inside and is shown small |
| Tiny object | too small at 640 px | Partly. A full-size crop helps the sequence (0 to 17 of 23), but not this object reliably |
| Dark water | reflection of the person on the pier | Supported |
| Whole-frame box | tilted horizon | Supported, but tilt alone does not always cause it |

- **Limits:** the crops were centred on objects we already knew, so tiles in real use would do worse. Changing the pixels shows what the model reacts to, not why training made it so.
- **Nothing was changed.** These are test frames, so using them to tune would spoil the score.

## 2026-12-25: Measurements for the scaling questions
From `scripts/scaling.py`, saved in `results/modd2/scaling.json`. kope82 validation only, 308 obstacles, confidence 0.10, NMS 0.30, 1 thread, in the Linux container. The product, its settings and the test scores did not change.

| Setup | ms per frame | CPU seconds | Missed of 308 | False alarms (on water) |
|---|---|---|---|---|
| Product, 640 px | 91 | 0.0934 | 97 | 70 (20) |
| INT8, 640 px | 47 | 0.0474 | 99 | 63 (15) |
| 480 px | 48 | 0.0477 | 106 | 63 (8) |
| Every 2nd frame of our data, old boxes reused | half the work | half | 197 or 200 | 163 or 182 (75 or 79) |
| 1920x1080 shrunk to 640 px | 86 | 0.0866 | not measured | not measured |
| 1920x1080 in 8 tiles | 690 | 0.7016 | not measured | not measured |

- **INT8 costs the least:** half the time for 2 more misses. It was calibrated on 100 training frames. The last step of the network stays in normal numbers, because rounding boxes (0-640) and scores (0-1) together would destroy the scores.
- **480 px loses the tiny ones:** under 8 px it misses 58, not 42. At 8-16 px it misses fewer (40, not 48). It uses the same weights and was not trained again at 480 px.
- **Reusing old boxes doesn't work on this boat.** Our pictures are every 4th frame, so a reused box is 4 video frames old (0.4 s; the group's page gives 10 frames per second for its boat cameras). That is too harsh for a 10 fps stream. The labels of all frames are on disk, so we also compared our boxes with the labels 1 frame later (0.1 s): 232 of 311 missed, not 96 of 306. Labels reused as perfect boxes still miss 217 of 311. The reason is movement: a median of 12 px in 0.1 s (95 frames with one obstacle). Skipping frames needs a tracker or motion correction, which we did not build.
- **What "missed" means there:** overlap under 0.5. For a tiny object, a few pixels are enough, so the box is wrong but often still close.
- **8 tiles, not fewer:** 4 across and 2 down. The real overlap is 33% and 31%, because 3 across or 1 down would not cover the frame.
- **The 1920x1080 pictures are enlarged MODD2 frames,** good for timing only. They say nothing about small buoys.
- **Noise:** the 640 px rounds took 84, 99 and 91 ms, and the table run on 24 Dec had 83 ms. Compare setups inside this table, not with the README. INT8 speed also depends on the processor.
- **Cost:** one recording, so a difference of 2 obstacles may be luck.

## 2026-12-25: `/detect` keeps returning an object
- **Decision:** the list of boxes stays inside `boxes`, next to `annotated_image`. The README shows a sample response.
- **Reason:** the brief asks for boxes and an annotated copy, and a bare list has no place for the picture.
- **Cost:** a test that expects a bare list would fail. We think that is unlikely, because the brief doesn't name the upload field either.

## 2026-12-25: Scoring commands in the README run in the tools container
- **Problem:** in a new Python environment on the laptop, Windows Smart App Control blocked `pycocotools`, so the scoring command failed.
- **Decision:** only the download runs in plain Python. Everything else runs in the `boat-tools` container.
- **Cost:** a 2 GB image to build first.
- **The test set was run again for this,** with the frozen models and settings, only to check that the commands work. The output went to a throwaway folder. Nothing was tuned, and `results/` did not change.

## 2026-12-25: The two PyTorch models go in a GitHub release, not in git
- **Reason:** a reader needs them to repeat two rows of the results table without training. The product doesn't use them. `docs/reproduce.md` has the links and SHA-256 checksums.
- **Cost:** two more files to upload by hand, and the links work only once the release is published and the repo is public.

## 2026-12-25: The `placeholder` switch is removed
- **Reason:** it showed a warning on the page while the stock model stood in for ours. That ended on 24 Dec.
- **Cost:** `/health` has one field less. The model, its settings and the scores did not change.

## 2026-12-25: RSKD's answers to everyone on this task
- **MODD2 is approved** in place of MODD, because the MODD link was down. The README must name the dataset.
- **No dataset frames in a public repo.** The README gives the sequence, frame number and caption of each failure, and the images are shown in the video.
- **New deadline:** 28 Dec 2026, 11:59 PM IST.
- **Cost:** someone who reads only the README can't see the failures. The model, settings, splits and scores did not change.
