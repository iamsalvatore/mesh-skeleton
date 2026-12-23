"""Shapes whose skeleton is known in closed form, used to verify the extraction."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import trimesh


class ReferenceShape(ABC):
    """A solid around a known curve, at a constant distance ``radius``, centred at the origin.

    ``normal`` is the axis perpendicular to the plane that shows the curve best.
    """

    name: str
    radius: float
    has_loop: bool = False
    normal: int = 1

    @abstractmethod
    def mesh(self) -> trimesh.Trimesh:
        """Triangle mesh of the surface."""

    @abstractmethod
    def distance_to_axis(self, points: np.ndarray) -> np.ndarray:
        """Distance from points to the curve."""

    @abstractmethod
    def axis_samples(self, count: int) -> np.ndarray:
        """Points along the curve."""


class Sphere(ReferenceShape):
    """Ball; the curve shrinks to its centre."""

    name = "sphere"

    def __init__(self, radius: float = 0.5) -> None:
        self.radius = radius

    def mesh(self) -> trimesh.Trimesh:
        return trimesh.creation.icosphere(subdivisions=5, radius=self.radius)

    def distance_to_axis(self, points: np.ndarray) -> np.ndarray:
        return np.linalg.norm(points, axis=1)

    def axis_samples(self, count: int) -> np.ndarray:
        return np.zeros((1, 3))


class Capsule(ReferenceShape):
    """Cylinder with round ends; the curve is a segment along z."""

    name = "capsule"

    def __init__(self, half_length: float = 0.6, radius: float = 0.25) -> None:
        self.half_length = half_length
        self.radius = radius

    def mesh(self) -> trimesh.Trimesh:
        mesh = trimesh.creation.capsule(2 * self.half_length, self.radius, count=[64, 64])
        mesh.apply_translation(-mesh.bounds.mean(axis=0))
        return mesh

    def distance_to_axis(self, points: np.ndarray) -> np.ndarray:
        nearest = np.zeros_like(points)
        nearest[:, 2] = np.clip(points[:, 2], -self.half_length, self.half_length)
        return np.linalg.norm(points - nearest, axis=1)

    def axis_samples(self, count: int) -> np.ndarray:
        z = np.linspace(-self.half_length, self.half_length, count)
        return np.column_stack([0 * z, 0 * z, z])


class PerforatedCapsule(Capsule):
    """Capsule whose mesh lacks 2% of its faces, chosen at random."""

    name = "capsule with holes"

    def mesh(self) -> trimesh.Trimesh:
        mesh = super().mesh()
        mesh.update_faces(np.random.default_rng(0).random(len(mesh.faces)) > 0.02)
        return mesh


class Torus(ReferenceShape):
    """Ring around z; the curve is a closed circle."""

    name = "torus"
    has_loop = True
    normal = 2

    def __init__(self, ring_radius: float = 0.7, tube_radius: float = 0.2) -> None:
        self.ring_radius = ring_radius
        self.radius = tube_radius

    def mesh(self) -> trimesh.Trimesh:
        return trimesh.creation.torus(
            self.ring_radius, self.radius, major_sections=128, minor_sections=64
        )

    def distance_to_axis(self, points: np.ndarray) -> np.ndarray:
        return np.hypot(np.hypot(points[:, 0], points[:, 1]) - self.ring_radius, points[:, 2])

    def axis_samples(self, count: int) -> np.ndarray:
        angle = np.linspace(0, 2 * np.pi, count, endpoint=False)
        ring = self.ring_radius
        return np.column_stack([ring * np.cos(angle), ring * np.sin(angle), 0 * angle])


REFERENCE_SHAPES: tuple[type[ReferenceShape], ...] = (Sphere, Capsule, PerforatedCapsule, Torus)
