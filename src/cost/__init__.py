"""Repair cost: the catalogue in the database, the estimate, and the CSV seed.

The estimate (:mod:`src.cost.engine`) is a pure function of the damaged parts,
the lot details and a :class:`~src.cost.catalogue.Catalogue` loaded from the
database for one day. All amounts are US dollars; hryvnias are shown at the
NBU rate (:mod:`src.cost.rates`).
"""
