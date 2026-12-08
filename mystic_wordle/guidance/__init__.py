"""Learned guidance for the decoder search (README: direction 1).

constraints.py: exact viability checks of partial decoders (numpy).
search.py:      beam search over partial decoders, guided by a conditional predictor.
predictors.py:  conditional predictors (untrained mean-field; learned network, torch).
lmf.py:         the learned network: unrolled dictionary-aware mean-field with learned updates (torch).
"""
