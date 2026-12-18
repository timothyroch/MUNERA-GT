"""
Complete lazy public package surface for shared urban temporal memory.

Target path:
    urban_resilience_models/
        v2_hazard_conditioned_functional_ugnn/
            memory/
                __init__.py

Why this façade is lazy
-----------------------
Low-level hazard modules import direct memory submodules, for example:

    hazard.cross_attention.schemas
        -> memory.config

Python initializes ``memory.__init__`` before loading ``memory.config``.
Therefore the root initializer must not eagerly import higher-level packages
such as ``memory.hazard_queried_memory``, because that package imports the
still-initializing hazard cross-attention schemas and creates a circular
dependency.

This initializer preserves the complete root API without eager child imports:

- direct child imports such as ``memory.config`` remain safe;
- requesting one child namespace imports only that child;
- requesting ``memory.__all__``, a flattened public symbol, or collision audit
  data initializes the complete façade after the low-level import chain has
  finished;
- every child-declared public symbol is then exposed through a canonical short
  name, a deterministic qualified alias, or both.

Complete public children
------------------------
The root façade integrates:

- ``config``;
- ``schemas``;
- ``baseline_encoders``;
- ``recurrent_memory_encoder``;
- ``transformer_encoder``;
- ``temporal_attention``;
- ``urban_memory_encoder``;
- ``hazard_queried_memory``.

Collision policy
----------------
When multiple children export the same name:

- if every owner references the exact same Python object, the object is
  exported once;
- if owners reference distinct objects, one canonical short-name authority is
  selected and every noncanonical object receives:

      <child_package>__<public_name>

Root-reserved names, including child namespace names, always remain owned by
the root. A child object shadowed by a root-reserved name receives a qualified
alias even when it is the only child declaring that name.

The child package namespace remains the clearest fully qualified access path:

    memory.recurrent_memory_encoder.build_sequence_encoder
    memory.hazard_queried_memory.compute_hazard_queried_memory_diagnostics

Authority precedence
--------------------
Short-name authority follows:

1. ``schemas``;
2. ``config``;
3. ``hazard_queried_memory``;
4. ``urban_memory_encoder``;
5. ``temporal_attention``;
6. ``transformer_encoder``;
7. ``recurrent_memory_encoder``;
8. ``baseline_encoders``.

Private boundary
----------------
Only names declared by child ``__all__`` contracts are flattened. Importing
this root package alone performs no model execution, parameter hashing,
diagnostic computation, or global PyTorch mutation.
"""

from __future__ import annotations

from importlib import import_module
from threading import RLock
from types import MappingProxyType
from typing import Final


# =============================================================================
# Package identity and frozen public-surface policies
# =============================================================================


MEMORY_PACKAGE_VERSION: Final[str] = "0.2"

MEMORY_PUBLIC_API_POLICY: Final[str] = (
    "complete_lazy_child_declared_surface_with_explicit_collision_authority"
)

MEMORY_PRIVATE_API_POLICY: Final[str] = (
    "exclude_undeclared_and_underscore_prefixed_child_symbols"
)

MEMORY_IMPORT_SIDE_EFFECT_POLICY: Final[str] = (
    "root_import_loads_no_child_packages_until_namespace_or_public_api_access"
)

MEMORY_SHARED_OBJECT_COLLISION_POLICY: Final[str] = (
    "same_name_same_object_is_exported_once"
)

MEMORY_DISTINCT_OBJECT_COLLISION_POLICY: Final[str] = (
    "canonical_short_name_plus_deterministic_child_qualified_aliases"
)

MEMORY_COLLISION_ALIAS_SEPARATOR: Final[str] = "__"

MEMORY_PUBLIC_CHILDREN: Final[tuple[str, ...]] = (
    "config",
    "schemas",
    "baseline_encoders",
    "recurrent_memory_encoder",
    "transformer_encoder",
    "temporal_attention",
    "urban_memory_encoder",
    "hazard_queried_memory",
)

MEMORY_SHORT_NAME_AUTHORITY_PRECEDENCE: Final[tuple[str, ...]] = (
    "schemas",
    "config",
    "hazard_queried_memory",
    "urban_memory_encoder",
    "temporal_attention",
    "transformer_encoder",
    "recurrent_memory_encoder",
    "baseline_encoders",
)

MEMORY_PACKAGE_SCIENTIFIC_INTERPRETATION: Final[str] = (
    "learned_temporal_and_hazard_conditioned_memory_not_causal_effect"
)

MEMORY_LAZY_INITIALIZATION_POLICY: Final[str] = (
    "child_namespace_access_loads_one_child_complete_surface_access_loads_all"
)

MEMORY_CIRCULAR_IMPORT_POLICY: Final[str] = (
    "never_eagerly_import_hazard_queried_memory_during_memory_package_initialization"
)


# =============================================================================
# Root-owned export groups
# =============================================================================


_PACKAGE_IDENTITY_EXPORTS: Final[tuple[str, ...]] = (
    "MEMORY_PACKAGE_VERSION",
    "MEMORY_PUBLIC_API_POLICY",
    "MEMORY_PRIVATE_API_POLICY",
    "MEMORY_IMPORT_SIDE_EFFECT_POLICY",
    "MEMORY_SHARED_OBJECT_COLLISION_POLICY",
    "MEMORY_DISTINCT_OBJECT_COLLISION_POLICY",
    "MEMORY_COLLISION_ALIAS_SEPARATOR",
    "MEMORY_PUBLIC_CHILDREN",
    "MEMORY_SHORT_NAME_AUTHORITY_PRECEDENCE",
    "MEMORY_PACKAGE_SCIENTIFIC_INTERPRETATION",
    "MEMORY_LAZY_INITIALIZATION_POLICY",
    "MEMORY_CIRCULAR_IMPORT_POLICY",
)

_PUBLIC_NAMESPACE_EXPORTS: Final[tuple[str, ...]] = (
    "config",
    "schemas",
    "baseline_encoders",
    "recurrent_memory_encoder",
    "transformer_encoder",
    "temporal_attention",
    "urban_memory_encoder",
    "hazard_queried_memory",
)

_COLLISION_AUDIT_EXPORTS: Final[tuple[str, ...]] = (
    "MEMORY_PUBLIC_SHORT_NAME_AUTHORITIES",
    "MEMORY_PUBLIC_COLLISION_OWNERS",
    "MEMORY_PUBLIC_COLLISION_ALIASES",
    "MEMORY_PUBLIC_COLLISION_NAMES",
    "MEMORY_PUBLIC_DISTINCT_COLLISION_NAMES",
    "MEMORY_PUBLIC_SHARED_OBJECT_COLLISION_NAMES",
    "MEMORY_PUBLIC_RESERVED_NAME_ALIASES",
)


# =============================================================================
# Lazy initialization state
# =============================================================================


_PUBLIC_API_LOCK = RLock()
_PUBLIC_API_STATE = "uninitialized"


def _load_child_namespace(
    child_name: str,
) -> object:
    """
    Import exactly one public child and bind its namespace at the root.

    This path is safe for low-level imports such as ``memory.config`` because
    it does not initialize the complete flattened façade.
    """

    if child_name not in MEMORY_PUBLIC_CHILDREN:
        raise AttributeError(
            f"Unknown public memory child {child_name!r}."
        )

    existing = globals().get(
        child_name
    )
    if existing is not None:
        return existing

    child_module = import_module(
        f"{__name__}.{child_name}"
    )
    globals()[
        child_name
    ] = child_module
    return child_module


def _validate_child_public_surface(
    child_name: str,
    child_module: object,
) -> tuple[str, ...]:
    """Validate one child's declared ``__all__`` contract."""

    child_exports = getattr(
        child_module,
        "__all__",
        None,
    )

    if not isinstance(
        child_exports,
        tuple,
    ):
        raise RuntimeError(
            f"memory.{child_name} must define __all__ as a tuple."
        )

    if not child_exports:
        raise RuntimeError(
            f"memory.{child_name} must declare a nonempty public surface."
        )

    if len(
        child_exports
    ) != len(
        set(
            child_exports
        )
    ):
        duplicates = tuple(
            dict.fromkeys(
                name
                for name in child_exports
                if child_exports.count(
                    name
                ) > 1
            )
        )
        raise RuntimeError(
            f"memory.{child_name}.__all__ contains duplicates: "
            f"{duplicates!r}."
        )

    for public_name in child_exports:
        if not isinstance(
            public_name,
            str,
        ):
            raise TypeError(
                f"memory.{child_name} public names must be strings."
            )

        if not public_name:
            raise ValueError(
                f"memory.{child_name} public names must be nonempty."
            )

        if public_name.startswith(
            "_"
        ):
            raise RuntimeError(
                f"memory.{child_name} cannot expose private name "
                f"{public_name!r}."
            )

        if not hasattr(
            child_module,
            public_name,
        ):
            raise RuntimeError(
                f"memory.{child_name} declares missing public name "
                f"{public_name!r}."
            )

    return child_exports


def _initialize_public_api() -> None:
    """
    Initialize the complete flattened memory façade exactly once.

    Child imports and all collision calculations are performed into local
    structures first. Root bindings are committed only after the complete
    surface validates successfully.
    """

    global _PUBLIC_API_STATE

    if _PUBLIC_API_STATE == "initialized":
        return

    with _PUBLIC_API_LOCK:
        if _PUBLIC_API_STATE == "initialized":
            return

        if _PUBLIC_API_STATE == "initializing":
            raise RuntimeError(
                "The complete memory public API was requested recursively "
                "while it was still initializing. Import direct child "
                "submodules such as memory.config inside low-level modules "
                "instead of importing flattened names from memory."
            )

        _PUBLIC_API_STATE = "initializing"

        try:
            child_modules = {
                child_name: _load_child_namespace(
                    child_name
                )
                for child_name in MEMORY_PUBLIC_CHILDREN
            }

            child_exports = {
                child_name: _validate_child_public_surface(
                    child_name,
                    child_modules[
                        child_name
                    ],
                )
                for child_name in MEMORY_PUBLIC_CHILDREN
            }

            all_child_declared_names = {
                public_name
                for names in child_exports.values()
                for public_name in names
            }

            reserved_root_names = (
                set(
                    _PACKAGE_IDENTITY_EXPORTS
                )
                | set(
                    _COLLISION_AUDIT_EXPORTS
                )
                | set(
                    _PUBLIC_NAMESPACE_EXPORTS
                )
            )

            public_name_owners: dict[
                str,
                list[str],
            ] = {}

            for child_name in (
                MEMORY_SHORT_NAME_AUTHORITY_PRECEDENCE
            ):
                for public_name in child_exports[
                    child_name
                ]:
                    public_name_owners.setdefault(
                        public_name,
                        [],
                    ).append(
                        child_name
                    )

            pending_bindings: dict[
                str,
                object,
            ] = {}
            flattened_public_names: list[str] = []
            collision_alias_names: list[str] = []

            short_name_authorities: dict[
                str,
                str,
            ] = {}
            collision_owners: dict[
                str,
                tuple[str, ...],
            ] = {}
            collision_aliases: dict[
                str,
                tuple[str, ...],
            ] = {}
            reserved_name_aliases: dict[
                str,
                tuple[str, ...],
            ] = {}

            for public_name, owners_list in (
                public_name_owners.items()
            ):
                owners = tuple(
                    owners_list
                )
                owner_objects = tuple(
                    getattr(
                        child_modules[
                            owner
                        ],
                        public_name,
                    )
                    for owner in owners
                )

                root_reserved = (
                    public_name
                    in reserved_root_names
                )

                if root_reserved:
                    canonical_owner = "<memory-root>"
                    root_object = globals().get(
                        public_name
                    )
                else:
                    canonical_owner = owners[0]
                    root_object = owner_objects[0]
                    pending_bindings[
                        public_name
                    ] = root_object
                    flattened_public_names.append(
                        public_name
                    )

                short_name_authorities[
                    public_name
                ] = canonical_owner

                aliases_for_name: list[str] = []

                for owner, owner_object in zip(
                    owners,
                    owner_objects,
                    strict=True,
                ):
                    needs_alias = False

                    if root_reserved:
                        needs_alias = (
                            root_object is not owner_object
                        )
                    elif (
                        owner != canonical_owner
                        and root_object is not owner_object
                    ):
                        needs_alias = True

                    if not needs_alias:
                        continue

                    alias = (
                        f"{owner}"
                        f"{MEMORY_COLLISION_ALIAS_SEPARATOR}"
                        f"{public_name}"
                    )

                    if (
                        alias in reserved_root_names
                        or alias in all_child_declared_names
                        or alias in pending_bindings
                        or (
                            alias in globals()
                            and globals()[
                                alias
                            ]
                            is not owner_object
                        )
                    ):
                        raise RuntimeError(
                            "Generated memory collision alias conflicts with "
                            f"an existing public name: {alias!r}."
                        )

                    pending_bindings[
                        alias
                    ] = owner_object
                    aliases_for_name.append(
                        alias
                    )
                    collision_alias_names.append(
                        alias
                    )

                if root_reserved and aliases_for_name:
                    reserved_name_aliases[
                        public_name
                    ] = tuple(
                        aliases_for_name
                    )

                if len(
                    owners
                ) > 1:
                    collision_owners[
                        public_name
                    ] = owners
                    collision_aliases[
                        public_name
                    ] = tuple(
                        aliases_for_name
                    )

            collision_names = tuple(
                collision_owners
            )
            distinct_collision_names = tuple(
                name
                for name, aliases in (
                    collision_aliases.items()
                )
                if aliases
            )
            shared_object_collision_names = tuple(
                name
                for name, aliases in (
                    collision_aliases.items()
                )
                if not aliases
            )

            audit_bindings = {
                "MEMORY_PUBLIC_SHORT_NAME_AUTHORITIES": (
                    MappingProxyType(
                        dict(
                            short_name_authorities
                        )
                    )
                ),
                "MEMORY_PUBLIC_COLLISION_OWNERS": (
                    MappingProxyType(
                        dict(
                            collision_owners
                        )
                    )
                ),
                "MEMORY_PUBLIC_COLLISION_ALIASES": (
                    MappingProxyType(
                        dict(
                            collision_aliases
                        )
                    )
                ),
                "MEMORY_PUBLIC_COLLISION_NAMES": (
                    collision_names
                ),
                "MEMORY_PUBLIC_DISTINCT_COLLISION_NAMES": (
                    distinct_collision_names
                ),
                "MEMORY_PUBLIC_SHARED_OBJECT_COLLISION_NAMES": (
                    shared_object_collision_names
                ),
                "MEMORY_PUBLIC_RESERVED_NAME_ALIASES": (
                    MappingProxyType(
                        dict(
                            reserved_name_aliases
                        )
                    )
                ),
            }

            public_all = (
                *_PACKAGE_IDENTITY_EXPORTS,
                *_COLLISION_AUDIT_EXPORTS,
                *_PUBLIC_NAMESPACE_EXPORTS,
                *flattened_public_names,
                *collision_alias_names,
            )

            if len(
                public_all
            ) != len(
                set(
                    public_all
                )
            ):
                duplicates = tuple(
                    dict.fromkeys(
                        name
                        for name in public_all
                        if public_all.count(
                            name
                        ) > 1
                    )
                )
                raise RuntimeError(
                    "memory.__all__ would contain duplicate names: "
                    f"{duplicates!r}."
                )

            for public_name in public_all:
                if not isinstance(
                    public_name,
                    str,
                ):
                    raise TypeError(
                        "memory.__all__ must contain only strings."
                    )

                if not public_name:
                    raise ValueError(
                        "memory.__all__ cannot contain empty names."
                    )

                if public_name.startswith(
                    "_"
                ):
                    raise RuntimeError(
                        "memory.__all__ cannot expose private name "
                        f"{public_name!r}."
                    )

            # Commit only after every local validation succeeds.
            globals().update(
                child_modules
            )
            globals().update(
                pending_bindings
            )
            globals().update(
                audit_bindings
            )
            globals()[
                "__all__"
            ] = tuple(
                public_all
            )

            for public_name in public_all:
                if public_name not in globals():
                    raise RuntimeError(
                        "memory.__all__ declares missing public name "
                        f"{public_name!r}."
                    )

            _PUBLIC_API_STATE = "initialized"

        except Exception:
            _PUBLIC_API_STATE = "uninitialized"
            raise


# =============================================================================
# PEP 562 lazy module hooks
# =============================================================================


def __getattr__(
    name: str,
) -> object:
    """
    Resolve child namespaces individually and flattened names collectively.
    """

    if name in MEMORY_PUBLIC_CHILDREN:
        return _load_child_namespace(
            name
        )

    if name == "__all__":
        _initialize_public_api()
        return globals()[
            "__all__"
        ]

    _initialize_public_api()

    try:
        return globals()[
            name
        ]
    except KeyError as error:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}"
        ) from error


def __dir__() -> list[str]:
    """
    Return currently bound names without forcing complete initialization.

    Once the public API has been initialized, the complete ``__all__`` surface
    is included automatically.
    """

    names = set(
        globals()
    )
    names.update(
        MEMORY_PUBLIC_CHILDREN
    )

    public_all = globals().get(
        "__all__"
    )
    if isinstance(
        public_all,
        tuple,
    ):
        names.update(
            public_all
        )

    return sorted(
        names
    )
