"""VBS event classification at FCC-ee with two independent neural networks.

* ``sb``    : binary network, VBS signal versus background (sigmoid output);
* ``multi`` : multiclass network over the VBS signal channels, optionally with an
              extra "background" output trained on the background that the
              ``sb`` network finds most signal-like.

The two networks are combined in a cascade (``sb`` cut, then ``multi`` decision)
whose predicted classes define the signal regions used in the statistical
analysis (datacards for Combine).
"""
