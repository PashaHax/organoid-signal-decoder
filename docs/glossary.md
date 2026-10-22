# Glossary

Terms used in the recordings, code and results. Each definition starts with the general
meaning, then adds project details where they help.

## Action potential

A brief change in the voltage across a nerve cell's outer membrane that travels along the
cell and carries a signal. An electrode outside the cell picks up a small voltage change
associated with it, which we call a spike in the recording.

## Attention (in a neural network)

A learned way of combining information by giving different inputs different weights.
Our encoder uses attention across time and across recorded units, and the whole-well model
uses it to combine short windows into one prediction for a recording.
The mechanism is described in [Attention Is All You Need](https://arxiv.org/abs/1706.03762).

## Balanced accuracy

The fraction of examples classified correctly within each class, averaged equally across
classes. This stops a common class from dominating the score just because it has more
examples. For our four-class age task, guessing independently of age gives an expected
balanced accuracy of 0.25
([scikit-learn definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.balanced_accuracy_score.html)).

## Bandpass filter

A processing step that keeps signals within a chosen frequency range and reduces signals
outside it. We use 300-3000 Hz to help separate fast spikes from slow voltage changes and
higher-frequency noise.

## Baseline model

A reference method that a proposed model must be compared against on the same task and
test data. Our main age baseline is logistic regression on nine activity measurements,
such as firing rate, bursting and synchrony.

## Batch / batch effect

A batch is a group of samples prepared together, such as organoids grown in the same
production run. A batch effect is a systematic difference between such groups caused by
how they were made or measured, which can obscure the biological difference we want to
study. We hold out whole KCL batches to check whether a model works beyond its training batch.

## Burst

A short period of closely spaced spikes on one recorded unit or electrode. Definitions
vary across analyses, so the timing and spike-count rules matter. Our KCL analysis identifies
bursts as runs of at least five spikes with each gap below 100 milliseconds.

## Channel

One recorded stream of measurements, usually voltage from an electrode. A channel is not
necessarily one neuron: it may pick up several nearby cells, and one cell may appear on
several channels.

## DANDI

An online archive for sharing neuroscience recordings and their experimental descriptions.
We download several datasets from it by their six-digit identifiers, such as `001336`.
See the [DANDI introduction](https://docs.dandiarchive.org/introduction/).

## Days post dissociation

The number of days since tissue was separated into individual cells or smaller groups of
cells and replated. This is the age used for the KCL task, so day 6 means six days after
dissociation, not six days since the original organoid started growing.

## Electrode

A small conductive contact used to measure electrical signals near cells or deliver an
electrical stimulus. In an MEA recording it measures voltage outside the cells, rather
than directly measuring the voltage inside one neuron.

## Evoked response

Biological activity caused by a stimulus, such as neurons firing after an electrical pulse.
It must be separated from the stimulation artifact. A window recorded after a pulse may
contain no response, so our post-stimulus labels do not by themselves prove one occurred.

## Fine-tuning

Training a previously trained model on a particular task using examples with known answers,
such as recording ages. The encoder's weights can be updated along with the final prediction
layer, or kept fixed while only that layer is trained (a frozen encoder).

## Firing rate

The number of detected spikes divided by the time observed, usually reported in hertz (Hz),
or spikes per second. For example, 30 spikes in 10 seconds is 3 Hz. For unsorted electrode
recordings, this describes activity on the electrode, not necessarily one neuron's rate.

## HD-MEA

A high-density microelectrode array, with many closely spaced electrode contacts for
measuring activity across a small area. The number of contacts on the device can be larger
than the number of channels recorded at the same time.

## Held-out test set

Data kept separate from training, tuning and model selection, used to measure how well
the chosen model works on unseen examples. In this project, KCL batch 3 is reserved for
the final test and is also excluded from pretraining.

## Leave-one-batch-out

A way to evaluate a model by training on some batches and testing on a whole batch it has
never seen, then repeating with a different batch left out. Our KCL development comparison
trains on batch 1 and tests on batch 2, then swaps them, while batch 3 stays reserved.

## Leave-one-out cross-validation

Repeatedly training on all examples except one and testing on that one, until every example
has been left out once. This differs from leaving out a whole group: related recordings
can still appear on both sides of an individual-example split, making the result too
optimistic for unseen organoids or batches.
See [scikit-learn's leave-one-out example](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.LeaveOneOut.html).

## Logistic regression

A classification model that combines input measurements with learned weights to estimate
class probabilities. Despite its name, it can predict categories, such as our four age
classes, rather than a continuous number.
See [scikit-learn's logistic regression guide](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression).

## MEA

A microelectrode array: multiple electrode contacts arranged together to measure electrical
activity at several locations, and sometimes to stimulate cells. Our datasets include
arrays with very different layouts and numbers of recorded electrodes.

## Network burst

A brief period when many recorded units or electrodes fire together, rather than a burst
on just one. Our KCL feature counts an event when at least 25% of active electrodes, and
at least three electrodes, have spikes in the same 100-millisecond interval, merging
consecutive qualifying intervals into one event.

## NWB

Neurodata Without Borders, a standard for storing neuroscience recordings with information
about the experiment, subjects and recording hardware. An NWB file can contain raw voltage
or already-detected spike times, so the extension alone does not tell us which data it holds.
See the [NWB overview](https://nwb.org/).

## Organoid

A three-dimensional tissue grown from stem cells that reproduces some features of an organ.
Here it means a neural or brain organoid used to study developing nerve cells and their
activity, not a complete brain.

## Out-of-distribution

Describes data that differs from what a model was trained on, for example recordings from
a different lab, device or developmental stage. Predictions can be less reliable on such
data, which is why we test across batches and labs.

## Sampling rate

How many measurements are recorded per second on each channel, measured in hertz (Hz).
For example, 30 kHz means 30,000 voltage samples per second, not 30,000 spikes per second.

## Self-supervised pretraining

Training a model on a task whose targets come from the recordings themselves, without
manually supplied age or condition labels. Our encoder learns to predict hidden spike
counts from the visible parts of a recording before being used for a labeled task.

## Spike

A brief event in an electrical recording associated with a nearby neuron's action potential.
Our detector marks negative voltage crossings relative to the estimated noise level, so
a detected spike is an estimate that can include errors or overlapping cells' signals.

## Spike sorting

Grouping detected spikes by their shapes and other recording information to estimate which
neuron produced each one. It produces separate spike-time lists for estimated neurons
(often called units), rather than simply counting all detected spikes on each electrode.

## Spontaneous activity

Neural activity that occurs without a deliberately applied stimulus. It provides a
comparison for activity measured after stimulation, though a nearby pulse's effects can
persist and must be considered when choosing comparison windows.

## Stimulation artifact

A voltage disturbance caused directly by the stimulation pulse or recording hardware,
rather than by neurons firing in response. We mask a short interval around each detected
pulse so the artifact is not counted as spikes.

## Synchrony

How closely activity on different recorded units or electrodes follows the same timing.
Our KCL feature measures the average correlation between active electrodes' spike counts
in 100-millisecond bins. Similar timing does not by itself prove that two neurons are
directly connected.

## Threshold detection

Finding candidate spikes when the recorded voltage crosses a chosen cutoff, usually after
filtering and relative to the estimated noise level. Our default detector uses negative
crossings at five times that noise estimate, while KCL conversion uses six times.
