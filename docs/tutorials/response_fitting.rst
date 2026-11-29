Fitting the model to recorded activity
======================================

.. currentmodule:: connectome_interpreter.response_fitting

You have calcium imaging traces from a few cell types, recorded while a stimulus changed. You want the :doc:`rate model<simple_model>` of the circuit to reproduce them, so that you can then look inside the fitted model: which neurons are excitable, which are slow, which paths carry the response. :py:func:`~connectome_interpreter.activation_maximisation.train_model` adjusts the model's parameters (excitability :math:`\beta`, baseline :math:`I`, time constant :math:`\tau`, optionally weights) to make the model's output match the data.

The model's activity and a recording are not directly comparable, for three reasons. The functions in :py:mod:`~connectome_interpreter.response_fitting` deal with one each.

1. The indicator is slow
--------------------------
GCaMP fluorescence is a delayed, smoothed version of neural activity: after a brief burst of activity it rises quickly and then decays over a few hundred milliseconds (about 300 ms for GCaMP6f). If the model were fitted to fluorescence directly, it would have to make its neurons slow to imitate the indicator, and the fitted time constants would describe GCaMP rather than the neurons.

:py:class:`ExponentialSensor` instead turns the model's activity into *predicted fluorescence*, which is then compared with the recording. Each moment of activity leaves a trail that decays as :math:`e^{-t/\tau_\text{sensor}}`; the predicted fluorescence at time :math:`t` is the sum of the trails left by all activity up to :math:`t`:

.. math::
    F(t) = \sum_{s \leq t} r(s)\, k(t - s), \qquad k(t) \propto e^{-t/\tau_\text{sensor}}

Only activity at or before :math:`t` contributes (the indicator cannot respond to activity that has not happened yet). The kernel :math:`k` sums to 1, so a constant activity level gives the same constant fluorescence: the sensor only smooths changes.

The alternative, estimating activity from the fluorescence ("deconvolution") and fitting to that, sharpens the trace and amplifies its noise. Going from model to fluorescence only smooths, which is stable.

Pass it with ``train_model(..., output_transform=sensor.output_transform)``; ``sensor.apply(trace)`` does the same on a numpy array, e.g. for plotting. Keep :math:`\tau_\text{sensor}` fixed: both it and the neurons' :math:`\tau` slow the trace down, so the data cannot tell them apart.

2. The units differ
--------------------
Fluorescence is in arbitrary units (e.g. :math:`\Delta F/F`), with a baseline and a scale that vary between preparations and indicators. Model activity lies between 0 and 1. :py:func:`make_affine_readout_loss` therefore maps each recorded cell type ("channel") onto its data with its own scale :math:`a` and offset :math:`b` before measuring the error:

.. math::
    \text{data} \approx a \cdot \text{model} + b, \qquad a \geq 0

:math:`a` and :math:`b` are not learned. Every time the loss is computed, they are recalculated with the least-squares formula (the best straight line from model to data, as in a linear regression), so the model is judged on the *shape* of each trace, not on its amplitude or baseline. :math:`a \geq 0` means that more activity cannot be read out as less fluorescence.

If the model's activity shrank towards 0, a large enough :math:`a` could still blow it up to match the data. A penalty on large :math:`a` prevents this.

With several stimuli (one trial each, i.e. one ``batch`` each in the targets), each cell type gets one :math:`a` and :math:`b` across all of them, so the relative amplitudes of its responses to different stimuli still count. Not every cell type needs to be recorded with every stimulus. Validation trials are scored with the :math:`a` and :math:`b` fitted on the training trials. Response amplitudes are not compared across cell types.

.. note::
    Because amplitude is no longer judged, whether a neuron operates in the steep or the saturating part of its activation curve is only constrained by the *shape* of the response (e.g. a response that grows less and less with stronger stimuli). If the data show no saturation, the fitted model's saturation is arbitrary and should not be interpreted.

3. The recording starts mid-way
--------------------------------
At the start of a recording in the brain, neurons are usually not silent: they have baseline activity, shaped by what the animal experienced before. In circuits with recurrent excitation, activity can outlast the stimulus that caused it, so the same input can leave the network in different states depending on its history. The model should start from a comparable state. If it started from silence, its output would mix two things: settling to a baseline, and responding to the stimulus. Only the response is what we want to compare with the recording.

This comparable state is the model's **steady state**: the activity it settles to when the input is held constant until activity stops changing, computed by :py:func:`network_fixed_point`. Which input to hold, and whether to prime the model first, depends on what is known about the history.

**Continuously varied stimulus** (e.g. luminance changing over time). The stimulus before the recording is known. Start from the steady state under the stimulus value at the start of the recording:

.. code-block:: python

    from functools import partial

    start_fn = make_initial_state_fn(
        partial(network_fixed_point, sensory_values=inputs[0, :, 0]),
        warm_start_kw="initial_state",   # start from the previous training step's result: faster
    )
    train_model(model, inputs, targets, initial_state=start_fn, ...)

**Stimulus turned on and off** (e.g. odour pulses in clean air). Activity before the first presentation is unknown. As a work around, **prime** the model: present the stimulus once, then remove it and let activity settle. Some neurons may stay active without input.

.. code-block:: python

    import torch

    def primed_start(model, priming_input, settle_input=None):
        """Run priming_input (sensory neurons x time steps); then, if settle_input
        is given, hold the input there until activity stops changing."""
        state = torch.zeros(model.all_weights.shape[0], device=model.all_weights.device)
        with torch.no_grad():
            for t in range(priming_input.shape[1]):
                state = network_step(model, state, priming_input[:, t])
        if settle_input is None:
            return state
        return network_fixed_point(model, settle_input, initial_state=state)

    start_fn = make_initial_state_fn(
        partial(primed_start, priming_input=one_presentation, settle_input=no_stimulus)
    )

If the real gap between presentations was too short for activity to settle, append the gap to the priming input and leave out ``settle_input``.

With several stimuli (one trial each), prime each trial with its own stimulus and return the steady states stacked, one row per trial (e.g. ``torch.stack([primed_start(model, p, s) for p, s in ...])``); ``train_model`` splits them between training and validation trials.

In both cases the steady state depends on the parameters being fitted (more excitable neurons settle higher), so :py:func:`make_initial_state_fn` makes :py:func:`~connectome_interpreter.activation_maximisation.train_model` recalculate it at every training step. It is computed without gradients, so each update adjusts the parameters to change the response *given the current steady state*, although that state also changes with the parameters. This saves the memory and time of backpropagating through the priming and settling steps, which matters at connectome scale.

**Small networks (up to 256 neurons).** :py:func:`nonlinear_network_steady_state` calculates the steady state directly, and also tells the training how it shifts with each parameter; pass ``detach=False`` so that this information reaches the training. For a continuously varied stimulus, use it in place of :py:func:`network_fixed_point`. For a stimulus turned on and off, start it from the primed state:

.. code-block:: python

    def primed_steady_state(model, priming_input, settle_input):
        primed = primed_start(model, priming_input)
        return nonlinear_network_steady_state(model, settle_input, initial_state=primed)

    start_fn = make_initial_state_fn(
        partial(primed_steady_state, priming_input=one_presentation, settle_input=no_stimulus),
        detach=False,
    )

It finds a steady state close to the primed state, usually the one that settling would reach. A ``LinearNetwork`` has only one steady state per input, so priming is not needed: use :py:func:`linear_network_steady_state`, at any size.

In all cases, build the model with ``sensory_input_mode="replace"``, so that the stimulus *sets* the sensory neurons' activity; otherwise the steady state is not well defined.

Which samples to score
-----------------------
Often only the response after a stimulus change is of interest. :py:func:`build_raw_window_targets` takes the recorded traces, the time steps at which the stimulus changed, and a window length, and returns targets covering only the windows after each change. Run the model with one time step per imaging sample, so that time step :math:`t` of the model corresponds to sample :math:`t` of the recording.

Fitting cell types rather than neurons
---------------------------------------
Imaging often records a cell type, not an identified neuron. ``train_model(..., target_node_groups={channel_id: [neuron indices]})`` compares each channel with the average activity of its member neurons. Parameters are shared within each group of ``idx_to_group`` (e.g. a cell type) when the model is built.

After the fit
--------------
- :py:func:`simulate_trace` runs the fitted model and returns the chosen neurons or cell types as a table; :py:func:`affine_readout_solve` maps a trace to the recording's units, and :py:func:`r2` scores it.
- ``model.node_parameter("slope")`` (or ``"bias"``, ``"tau"``) gives each neuron's fitted value.
- :py:func:`save_fit` stores the fitted model; :py:func:`rebuild_network` recreates it later.

A worked example on the whole FAFB connectome, and on a small circuit, is in section 4 of the `gradient methods notebook <https://colab.research.google.com/drive/1mmgW5Od2aB6MylfABs5sEZNLrcUK3Ws1>`_.
