"""The shared structure of every method (docs/unified_framework.md):

* ``agent``     the Agent base class: preprocessing and the one ``update`` template
                (signal -> learn -> next action).
* ``signals``   block 1: backups, value maps (differential, PopArt) and the TD error.
* ``operator``  block 3: one five-stage update operator; every optimizer is a preset of it.
"""
