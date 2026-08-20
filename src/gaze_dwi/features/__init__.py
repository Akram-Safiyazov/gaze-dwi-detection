"""The six feature families computed on each 90 s window.

Five of them read the fixation table produced by identification by two-means
clustering, and describe behaviour at the level of glances:

    allocation   how fixation time and count are spread across the regions
    glance       how often and how regularly each region is checked
    scanpath     the region sequence read as a Markov chain
    dispersion   the spread and clustering of the fixation cloud
    oculomotor   the distributions of fixation duration and saccade amplitude

The sixth reads the 60 Hz waveform directly and needs no fixation detection at
all:

    waveform     gaze position, velocity and speed, plus measures of how the
                 trace evolves: fractal dimension, decorrelation time, sample
                 entropy, and the detrended-fluctuation exponent

``recurrence`` supplies the recurrence quantification used by the scanpath
recurrence construct.

Every function here computes one eye at a time and never mixes the two. The eyes
are averaged only at the very end of the build, once each has been measured on
its own terms.
"""
