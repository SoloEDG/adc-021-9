"""Explicit shared-projection semantics.

The sharing relationship and every parameter identity are *declared by the
caller* (a ``SharingPlan`` / JSON declaration).  This module never infers
sharing from parameter names, name similarity, or the current contents of
arrays: two numerically equal matrices stay independent unless a declaration
binds their tower slots to one logical parameter identity.

A model has six canonical tower slots::

    left_w1, left_b1, left_w2      (image/left tower)
    right_w1, right_b1, right_w2   (text/right tower)

The front layers (``*_w1``/``*_b1``) are independent logical parameters.
A shared final projection binds ``left_w2`` and ``right_w2`` to a single
logical identity (for example ``shared_proj``); the state then stores exactly
one parameter array and one Adam ``m``/``v`` pair for that identity.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

#: Every conventional tower parameter slot produced by :mod:`contrastive.towers`.
CANONICAL_SLOTS: tuple[str, ...] = (
    'left_w1', 'left_b1', 'left_w2',
    'right_w1', 'right_b1', 'right_w2',
)

#: The two final-layer projection slots that may be explicitly shared.
PROJECTION_SLOTS: tuple[str, ...] = ('left_w2', 'right_w2')

_SHARING_FORMAT = 'sharing-v1'
_IDENT_RE = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError('%s must be a positive integer' % name)
    return value


@dataclass(frozen=True)
class ShareGroup:
    """One explicitly declared shared logical parameter.

    ``identity`` is the single logical parameter name used in ``State.params``
    /``m``/``v`` and in checkpoints.  ``members`` are the canonical tower slots
    bound to it.  ``shape`` is optional and only used for extra validation.
    """

    identity: str
    members: tuple[str, ...]
    shape: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.identity, str) or not _IDENT_RE.match(self.identity):
            raise ValueError('share group id must be a nonempty identifier')
        members = tuple(self.members)
        if len(members) < 2:
            raise ValueError('share group %r needs at least two distinct member slots' % self.identity)
        if len(set(members)) != len(members):
            raise ValueError('share group %r repeats a member slot' % self.identity)
        object.__setattr__(self, 'members', members)
        if self.shape is not None:
            shape = tuple(self.shape)
            if not shape or any(isinstance(s, bool) or not isinstance(s, int) or s < 1 for s in shape):
                raise ValueError('share group %r has invalid shape' % self.identity)
            object.__setattr__(self, 'shape', shape)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {'id': self.identity, 'members': list(self.members)}
        if self.shape is not None:
            out['shape'] = list(self.shape)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> 'ShareGroup':
        if not isinstance(data, Mapping):
            raise ValueError('share group must be an object')
        identity = data.get('id') or data.get('identity')
        members = data.get('members') or data.get('slots')
        shape = data.get('shape')
        if not isinstance(identity, str) or not _IDENT_RE.match(identity):
            raise ValueError('share group id must be a nonempty identifier')
        if not isinstance(members, (list, tuple)) or len(members) < 2:
            raise ValueError('share group %r needs at least two member slots' % identity)
        members = tuple(str(m) for m in members)
        if len(set(members)) != len(members):
            raise ValueError('share group %r repeats a member slot' % identity)
        parsed_shape = None
        if shape is not None:
            if not isinstance(shape, (list, tuple)) or not shape:
                raise ValueError('share group %r has invalid shape' % identity)
            parsed_shape = tuple(_positive_int(s, 'shape') for s in shape)
        return cls(identity, members, parsed_shape)


class SharingPlan:
    """Complete, explicit slot-to-logical-parameter identity map.

    Instances are immutable in their declaration (the derived maps are
    precomputed).  Equality/fingerprint cover the full declaration, so a
    checkpoint can prove it recovered the exact sharing relationship.
    """

    def __init__(
        self,
        left_dim: int,
        right_dim: int,
        hidden: int,
        embedding: int,
        groups: Sequence[ShareGroup | Mapping[str, Any]] = (),
        owner: str = 'coordinator',
    ) -> None:
        self.left_dim = _positive_int(left_dim, 'left_dim')
        self.right_dim = _positive_int(right_dim, 'right_dim')
        self.hidden = _positive_int(hidden, 'hidden')
        self.embedding = _positive_int(embedding, 'embedding')
        if not isinstance(owner, str) or not owner:
            raise ValueError('optimizer owner must be a nonempty label')
        # This delivery has exactly one optimizer committer: the coordinator
        # (the parent Trainer process).  Workers never own Adam state.
        if owner != 'coordinator':
            raise ValueError('only the coordinator may commit optimizer state in this delivery')
        self.owner = owner

        self.slot_shapes: dict[str, tuple[int, ...]] = {
            'left_w1': (self.left_dim, self.hidden),
            'left_b1': (self.hidden,),
            'left_w2': (self.hidden, self.embedding),
            'right_w1': (self.right_dim, self.hidden),
            'right_b1': (self.hidden,),
            'right_w2': (self.hidden, self.embedding),
        }

        normalized: list[ShareGroup] = []
        seen_slots: dict[str, str] = {}
        seen_identities: set[str] = set()
        for raw in groups:
            group = raw if isinstance(raw, ShareGroup) else ShareGroup.from_dict(raw)
            if group.identity in CANONICAL_SLOTS:
                raise ValueError(
                    'share identity %r collides with a canonical slot name; '
                    'choose a distinct logical id such as "shared_proj"' % group.identity)
            if group.identity in seen_identities:
                raise ValueError('duplicate share identity %r' % group.identity)
            seen_identities.add(group.identity)
            if group.shape is not None and any(
                group.shape != self.slot_shapes[m] for m in group.members
                if m in self.slot_shapes
            ):
                raise ValueError('share group %r declared shape %s inconsistent with tower shapes'
                                 % (group.identity, group.shape))
            for slot in group.members:
                if slot not in self.slot_shapes:
                    raise ValueError('unknown tower slot %r in share group %r' % (slot, group.identity))
                expected = self.slot_shapes[slot]
                if group.shape is not None and group.shape != expected:
                    raise ValueError('share group %r shape %s does not match slot %s shape %s'
                                     % (group.identity, group.shape, slot, expected))
            member_shape = self.slot_shapes[group.members[0]]
            for slot in group.members[1:]:
                if self.slot_shapes[slot] != member_shape:
                    raise ValueError(
                        'cannot share slots %s and %s: shapes %s vs %s'
                        % (group.members[0], slot, member_shape, self.slot_shapes[slot]))
            for slot in group.members:
                if slot in seen_slots:
                    raise ValueError(
                        'conflicting sharing declaration: slot %r is bound to both %r and %r'
                        % (slot, seen_slots[slot], group.identity))
                seen_slots[slot] = group.identity
            normalized.append(ShareGroup(group.identity, tuple(group.members), member_shape))

        self.groups: tuple[ShareGroup, ...] = tuple(normalized)

        # Default: every canonical slot is its own logical parameter.
        binding = {slot: slot for slot in CANONICAL_SLOTS}
        for group in self.groups:
            for slot in group.members:
                binding[slot] = group.identity
        self.binding: dict[str, str] = binding

        claimed = set(seen_slots)
        # Logical order: independent front/slot parameters first (canonical
        # order), then explicitly declared shared identities.
        logical_names = [slot for slot in CANONICAL_SLOTS if slot not in claimed]
        logical_names.extend(group.identity for group in self.groups)
        self.logical_names: tuple[str, ...] = tuple(logical_names)

        logical_shapes: dict[str, tuple[int, ...]] = {
            slot: self.slot_shapes[slot] for slot in self.logical_names if slot in self.slot_shapes
        }
        for group in self.groups:
            logical_shapes[group.identity] = group.shape or self.slot_shapes[group.members[0]]
        self.logical_shapes: dict[str, tuple[int, ...]] = logical_shapes

        self._fingerprint = hashlib.sha256(
            json.dumps(self.to_dict(), sort_keys=True, allow_nan=False).encode('utf-8')
        ).hexdigest()

    # ------------------------------------------------------------------ input
    @classmethod
    def independent(cls, left_dim: int, right_dim: int, hidden: int, embedding: int,
                    owner: str = 'coordinator') -> 'SharingPlan':
        """Declaration with no sharing: all six slots stay independent."""
        return cls(left_dim, right_dim, hidden, embedding, groups=(), owner=owner)

    @classmethod
    def shared_projection(cls, left_dim: int, right_dim: int, hidden: int, embedding: int,
                          identity: str = 'shared_proj',
                          members: Sequence[str] = PROJECTION_SLOTS,
                          owner: str = 'coordinator') -> 'SharingPlan':
        """Declare the two final projections as one logical parameter."""
        members = tuple(members)
        return cls(left_dim, right_dim, hidden, embedding,
                   groups=[ShareGroup(identity, members, (hidden, embedding))], owner=owner)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> 'SharingPlan':
        if not isinstance(data, Mapping):
            raise ValueError('sharing declaration must be a JSON object')
        if data.get('format', _SHARING_FORMAT) != _SHARING_FORMAT:
            raise ValueError('unsupported sharing declaration format %r' % data.get('format'))
        groups = [ShareGroup.from_dict(g) for g in data.get('groups', ())]
        try:
            return cls(
                data['left_dim'], data['right_dim'], data['hidden'], data['embedding'],
                groups=groups, owner=data.get('owner', 'coordinator'),
            )
        except KeyError as exc:
            raise ValueError('sharing declaration is missing required dimension %s' % exc.args[0]) from exc

    @classmethod
    def from_file(cls, path: str | Path) -> 'SharingPlan':
        """Load a sharing declaration JSON given as program input."""
        path = Path(path)
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError('cannot read sharing declaration %s: %s' % (path, exc)) from exc
        return cls.from_dict(data)

    @classmethod
    def groups_from_declaration(cls, data: Mapping[str, Any]) -> tuple[ShareGroup, ...]:
        """Parse only the group list of a caller-supplied declaration object."""
        return tuple(ShareGroup.from_dict(g) for g in data.get('groups', ()))

    # -------------------------------------------------------------- serialization
    def to_dict(self) -> dict[str, Any]:
        return {
            'format': _SHARING_FORMAT,
            'left_dim': self.left_dim,
            'right_dim': self.right_dim,
            'hidden': self.hidden,
            'embedding': self.embedding,
            'owner': self.owner,
            'groups': [g.to_dict() for g in self.groups],
        }

    def fingerprint(self) -> str:
        return self._fingerprint

    def __eq__(self, other: object) -> bool:
        return isinstance(other, SharingPlan) and self.to_dict() == other.to_dict()

    def __hash__(self) -> int:  # pragma: no cover - identity object is fine too
        return hash(self._fingerprint)

    def __repr__(self) -> str:
        return 'SharingPlan(%s)' % ', '.join(
            '%s->%s' % (slot, self.binding[slot]) for slot in CANONICAL_SLOTS)

    # ------------------------------------------------------------------ views
    def slot_view(self, logical_params: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Map canonical tower slots to the logical arrays they must use.

        Bound shared slots return the *same ndarray object*, so both towers
        read and (through pullback) differentiate one and the same matrix.
        The returned dict is the only parameter view handed to tower code and
        to worker processes.
        """
        view: dict[str, np.ndarray] = {}
        for slot in CANONICAL_SLOTS:
            identity = self.binding[slot]
            if identity not in logical_params:
                raise KeyError('logical parameter %r (slot %r) is missing from state'
                               % (identity, slot))
            view[slot] = logical_params[identity]
        return view

    def logical_owner_of_slot(self, slot: str) -> str:
        return self.binding[slot]


def check_equal_initial_members(slot_params: Mapping[str, np.ndarray], group: ShareGroup,
                                expected_shape: tuple[int, ...]) -> np.ndarray:
    """Validate one declared group's pre-existing slot arrays.

    A single logical parameter cannot start from two different matrices.  The
    caller must either declare sharing only after making the values identical
    (e.g. an explicit copy) or construct the logical state from one matrix.
    Identity of the sharing is still the declaration; equality alone is not
    sufficient elsewhere.
    """
    arrays = []
    for slot in group.members:
        if slot not in slot_params:
            raise ValueError('missing initial parameter slot %r for shared %r' % (slot, group.identity))
        arr = np.asarray(slot_params[slot], dtype=np.float64)
        if arr.shape != expected_shape or not np.isfinite(arr).all():
            raise ValueError('initial slot %r for shared %r has invalid shape/values'
                             % (slot, group.identity))
        arrays.append(arr)
    base = arrays[0]
    for slot, arr in zip(group.members[1:], arrays[1:]):
        if not np.array_equal(base, arr):
            raise ValueError(
                'inconsistent initial values for declared shared parameter %r: '
                'member slots %r and %r differ; make them identical or choose one '
                'logical matrix before declaring the share'
                % (group.identity, group.members[0], slot))
    return base
