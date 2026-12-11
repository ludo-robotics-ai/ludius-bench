"""Putting a person into the house: a body, a pose, and a face.

Everything that can be wrong raises `RenderError`: a silently mis-scaled or
T-posed avatar would produce a picture that looks fine in a contact sheet and
is worthless as a measurement.
"""
