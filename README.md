# Basketball Shot Audio and Vibration Classifier

A multimodal machine learning project developed for COMP_SCI 396/496 at Northwestern University. We explored whether the sounds and vibrations produced by a basketball shot could be used to identify how the ball interacted with the hoop and whether the shot was made, without relying on a camera.

A clean swish, a ball hitting the rim, and a ball striking the backboard each produce different acoustic and mechanical signatures. Our goal was to capture those signatures, build a labeled dataset, and train a classifier that could provide feedback during a shooting session.

## Hardware and sensor mounting

We instrumented a mini basketball hoop using an ESP32, a digital microphone, and two piezoelectric sensors. Rather than placing electronics inside the basketball, we attached the piezo discs to the hoop itself.

- **Rim piezo:** mounted on the metal rim bracket to capture vibrations from contact with the rim.
- **Backboard piezo:** mounted on the backboard to capture vibrations from contact with that surface.
- **INMP441 microphone:** captures airborne sound, including the sound of a ball passing through the net when there is little mechanical impact.
- **ESP32:** reads the three sensor channels and transfers event recordings to a laptop over USB serial.

<table>
  <tr>
    <td width="50%"><img src="docs/images/rim-piezo-detail.jpg" alt="Close-up of the piezo disc on the metal rim bracket" width="100%"><br>Rim-mounted piezo disc</td>
    <td width="50%"><img src="docs/images/backboard-piezo.jpg" alt="Piezo disc attached to the clear basketball backboard" width="100%"><br>Backboard-mounted piezo disc</td>
  </tr>
  <tr>
    <td><img src="docs/images/rim-sensor-mount.jpg" alt="Sensor mounting and wiring near the rim springs" width="100%"><br>Sensor mounting and wiring</td>
    <td><img src="docs/images/hoop-sensor-assembly.jpg" alt="Mini basketball hoop and wired sensor assembly on the workbench" width="100%"><br>Instrumented hoop during development</td>
  </tr>
</table>

## Development process

### 1. Test the sensors independently

Before collecting training data, we used the Arduino Serial Plotter to observe the piezo signals at rest and during taps on the rim and backboard. We also tested the microphone with swishes, rim impacts, backboard impacts, and background sounds.

These tests helped us choose trigger thresholds that were above ordinary background activity but sensitive enough to capture shot events. The separate piezo channels also gave us information about where an impact occurred, while the microphone gave us additional information about its sound.

### 2. Detect and segment shot events

Our initial firmware detected a threshold crossing on any of the three sensors and then recorded a one-second segment. This worked as an event collector, but beginning the recording after a trigger could miss the beginning of an impact.

We revised the firmware to use rolling buffers. When a sensor triggers, the ESP32 combines its recent history with new samples to produce a one-second window centered around the trigger:

```text
0.0 s                    0.5 s                    1.0 s
|----- pre-trigger -----|----- post-trigger ------|
                         ^
                    trigger boundary
```

| Channel | Sample rate | Samples per event |
| --- | ---: | ---: |
| Microphone | 16,000 Hz | 16,000 |
| Rim piezo | 2,000 Hz | 2,000 |
| Backboard piezo | 2,000 Hz | 2,000 |

The centered window allows us to examine the onset, peak, and decay of a shot more consistently. It also provides a baseline before the event. The trigger indicates an event of interest, not necessarily a successful shot; classification happens separately.

### 3. Collect and label a dataset

We captured shots on the instrumented hoop and manually labeled each event based on the observed result. The Python collector supports the following labels:

| Key | Class | Description |
| --- | --- | --- |
| `s` | `swish_make` | Made shot without rim or backboard contact |
| `m` | `rim_make` | Rim contact followed by a make |
| `x` | `rim_miss` | Rim contact followed by a miss |
| `b` | `backboard_make` | Backboard contact followed by a make |
| `v` | `backboard_miss` | Backboard contact followed by a miss |
| `n` | `noise` | Background sound or false trigger |

Each accepted event is saved as a NumPy `.npz` file containing all three channels, the sample rates, trigger indices, session, shooter, and label. A separate `.wav` file allows us to listen to the audio and verify the recording. A CSV index catalogs the examples. The centered collector also checks sample counts, reports pre- and post-trigger peaks, and lets the operator discard unwanted recordings.

### 4. Extract features and train the classifier

Rather than feeding the raw signals directly into a deep neural network, we used signal processing to produce a compact representation of each event. We explored audio and piezo features, including FFT-based frequency information and summaries of 13 Mel-frequency cepstral coefficients (MFCCs). Features such as signal energy, peak amplitude, rise time, and decay help characterize the intensity and timing of the impact.

By combining the audio and vibration information, we aimed to distinguish both the type of contact and the outcome of the shot.

We compared Random Forest, Logistic Regression, Support Vector Machine (SVM), and Multilayer Perceptron (MLP) classifiers. After tuning, we selected an SVM with a radial basis function (RBF) kernel.

```mermaid
flowchart TD
    A[Microphone and two piezo sensors] --> B[ESP32 event detection]
    B --> C[Centered one-second window]
    C --> D[Python collection and manual labeling]
    D --> E[Audio and vibration features]
    E --> F[Train and compare classifiers]
    F --> G[Tuned RBF SVM]
    G --> H[Shot-type prediction]
```

### 5. Evaluate the model

Our project evaluation summary reported approximately 69% accuracy and a macro F1 score of 0.73 for the tuned SVM. Clean swishes were the easiest class to recognize. The main errors were distinguishing makes from misses when the ball contacted the same surface.

This was an important finding: audio and vibration can provide useful information about the interaction with the hoop, but rim or backboard contact alone does not always indicate whether the ball eventually passed through the net.

These are historical project results, not a benchmark reproduced from the current repository. The full dataset, training notebook, split details, and trained model are not included here.

## Live demonstration

The intended live workflow uses the same sensing, segmentation, and feature extraction pipeline to produce predictions on a laptop as shots occur. The ESP32 handles acquisition rather than model training. Predicted shot classes can then be displayed to the shooter or accumulated into shooting statistics.

The firmware and collection scripts in this repository document the acquisition component. The live inference application and model artifact are not currently included.

## Reproduce the data collection

### Requirements

- ESP32 board with the Arduino ESP32 board package version 2.0.17 (the sketches use its legacy I2S API)
- INMP441 I2S microphone and two piezo sensors with appropriate ADC input conditioning/protection
- USB serial connection and Python 3

Sensor pin mapping for the centered firmware:

| Sensor signal | ESP32 connection |
| --- | --- |
| Rim piezo signal | GPIO 34 |
| Backboard piezo signal | GPIO 35 |
| Microphone SCK | GPIO 14 |
| Microphone WS | GPIO 15 |
| Microphone SD | GPIO 32 |
| Microphone VDD / GND | 3.3 V / GND |
| Microphone L/R | 3.3 V (right channel) |

The original microphone test and first collector use the left channel (L/R to GND); match the physical wiring to the sketch being used.

1. Upload the [piezo test](piezo_test/piezo_test.ino) and [microphone test](mic_test/mic_test.ino) independently and examine the sensor signals.
2. Adjust thresholds in [centered_collector.ino](centered_collector.ino) based on the observed noise floor and shot events. Upload the sketch using an appropriately named Arduino sketch folder.
3. Close the Arduino Serial Monitor. From the repository root, run:

```bash
python -m pip install numpy pyserial
python centered_collect.py
```

4. Select the ESP32 serial port (500000 baud), enter a shooter identifier, and wait about one second before taking the first shot.
5. After each capture, enter the corresponding label. Use `d` to discard an event or `q` to exit when prompted. Recordings will appear in `data/<session>/`, with metadata in `data/index.csv`.

Use the centered firmware with `centered_collect.py`, not the original collector, because the two versions use different audio formats and index schemas.

## Repository structure

| File or directory | Purpose |
| --- | --- |
| [`piezo_test/`](piezo_test/) | Independent vibration sensor testing |
| [`mic_test/`](mic_test/) | Independent microphone testing |
| [`data_c/`](data_c/) | Original event-triggered collection firmware and Python receiver |
| [`centered_collector.ino`](centered_collector.ino) | Revised firmware with pre-trigger buffers |
| [`centered_collect.py`](centered_collect.py) | Python receiver, labeling, validation, and data export |
| [`docs/images/`](docs/images/) | Photographs of the physical prototype |

## Next steps

- Test the model with additional shooters, shot types, and different hoops.
- Improve make/miss discrimination, potentially by adding a sensor near the net to verify when the ball passes through.
- Evaluate performance on continuous shooting sessions and measure end-to-end prediction latency.
- Publish the training notebook, model, and live inference application so the full pipeline can be reproduced.
