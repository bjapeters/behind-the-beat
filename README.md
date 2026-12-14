# Behind the Beat

Brad Peters and Kuno Rutty

A pianist can steer a generative drummer by swaying and nodding while playing. Two motion sensors map those gestures to a swung brush ballad and a funk groove. Sustained stillness leaves a quiet hi-hat on beats two and four.

[Watch the performance and compare the models](https://bjapeters.github.io/behind-the-beat/) · [Read the paper](Behind_the_Beat.pdf)

## Play in Max

Download and extract this repository or clone it. From the repository root run the following with Python 3.

```sh
python3 prepare_project.py
```

Open `instrument/Behind_the_Beat_Live/Movement_Triangle.maxpat` in Max 9 with Node for Max. Keep the files in that folder together. Leave Sensors off, enable the speaker, press Start and drag the triangle. No sensors or training are needed for manual playback.

Choose **Learned Score** for the performance model or **Encoder + decoder · matched references** for the later joint fine-tune. Set Variation to 0 and select listen 0 for deterministic model playback. Use listen 1 and 2 to audition the source phrases. The original model uses cached endpoint vectors. The joint version re-encodes the edited performances.

## Connect two WitMotion IMUs on macOS

Install [uv](https://docs.astral.sh/uv/), enable Bluetooth and run Head.command and Torso.command from `instrument/Mac_IMU_Setup`. Connect the head sensor first, then the torso sensor. Keep both windows open. The senders request 50 Hz and send OSC to localhost on UDP ports 45531 and 45532 respectively. The internal label `foot` refers to the torso stream.

Check that both readings respond to movement. Record six seconds each of stillness, swaying and nodding in that order, then enable Sensors. Set the tempo before playing.

## Explore the code

| Component | Source |
| --- | --- |
| Max patch and gesture mapping | [Movement_Triangle.maxpat](Movement_Triangle.maxpat), [motion_map.js](motion_map.js), [feel_triangle.js](feel_triangle.js) |
| Sensor transport | [run.py](run.py), [ble.py](ble.py), [protocol.py](protocol.py), [osc.py](osc.py) |
| Live generation and playback | [score_predictor.js](score_predictor.js), [btb_transfer.js](btb_transfer.js), [btb_drummer.js](btb_drummer.js) |
| MIDI preparation and NMF distances | [build_data.py](build_data.py), [evaluate.py](evaluate.py), [original_plan.py](original_plan.py) |
| Recorded groove paths | [paths.py](paths.py), [validation_graph.py](validation_graph.py) |
| Training | [Groove transfer](train.py), [score predictor](train_score.py), [joint fine-tuning](train_joint.py) |

The root files are the editable sources. The setup script assembles them with the bundled assets and dependencies. To rebuild, move the old instrument folder aside first. Save any edits made in Max back to the root before rebuilding.

## Training

Use a separate working copy for experiments. The training scripts write model files in place. The saved inputs include processed [Groove MIDI Dataset](https://magenta.tensorflow.org/datasets/groove) examples, an NMF basis, pair indices, training and validation routes, and the baseline encoder. See the dataset page for attribution and CC BY 4.0 terms. The brush sample credit is in Brushes_license.txt in the live folder.

For the post-performance experiment, install NumPy in a Python environment and run from the repository root after setup.

```sh
OPENBLAS_NUM_THREADS=1 python3 instrument/train_joint.py
```

This updates the encoder and decoder using the fixed predictor. It writes joint_encoder.npz, Behind_the_Beat_Live/joint_score.f32 and joint_metrics.json under instrument. Compare with the [saved validation results](joint_metrics.json). The four entries are interior loss, interior hit F1, endpoint loss and endpoint hit F1.

To explore the earlier stages, work from `instrument/training` with the archived requirements.txt plus SciPy and scikit-learn. Each stage can use the packaged inputs.

- Run `python3 paths.py` then `python3 validation_graph.py` to rebuild paths from the fixed NMF basis and pair plan.
- Run `python3 train_score.py` to fit the predictor on recorded interior phrases. To use its export, copy planner.f32 to ../Behind_the_Beat_Live/current.f32.
- Run `bash rerun.sh` to download and verify the Magenta checkpoint and train the recursive and graph variants. The graph export is graph/transfer.f32. Copy that to ../Behind_the_Beat_Live/graph.f32 to pair it with the newly trained graph/encoder.npz.
- For MIDI preprocessing, run `python3 build_data.py /path/to/gmd.zip` from the groove-eval subfolder with mido, NumPy and SciPy installed. Keep the original row order when using the saved route indices.

The packaged workflow starts from saved data and checkpoints. Rebuilding the NMF basis and held-out split from raw MIDI, and training the separate Full GrooVAE baseline from scratch, are outside this workflow.
