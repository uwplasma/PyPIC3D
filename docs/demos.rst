Demos
=====

Runnable examples live under ``demos/``, grouped into five families by solver:

.. list-table::
   :header-rows: 1
   :widths: 30 25 45

   * - Directory
     - Solver
     - Examples
   * - ``demos/standard_yee/``
     - ``electrodynamic_yee``
     - two-stream, Weibel, Orszag-Tang, Harris reconnection
   * - ``demos/collisions/``
     - ``electrodynamic_yee`` or 0-D (collisions only)
     - two-stream with MCC, MCC Maxwellianization, binary relaxation, equilibration
   * - ``demos/dark_matter/``
     - ``dark_matter_yee``
     - dark two-stream, dark Harris reconnection
   * - ``demos/static_metric_relativity/``
     - ``static_metric``
     - Blandford-Znajek monopole, Kerr orbits, Wald/Meissner
   * - ``demos/dynamical_relativity/``
     - ``dynamic_metric``, ``dynamic_metric_spherical_sym``
     - OS collapse, charged stellar collapse, spherical Cartoon collapse, relativistic two-stream


Standard Yee
------------

Two-Stream Instability
~~~~~~~~~~~~~~~~~~~~~~

.. figure:: images/two_stream_vortex.png
   :alt: 1D phase-space density of two counter-streaming electron beams
   :align: center
   :width: 80%

   two-stream instability phase-space diagram.

The two-stream instability demo uses one tile:

.. code-block:: bash

   PyPIC3D --config demos/standard_yee/two_stream/two_stream.toml

Weibel Instability
~~~~~~~~~~~~~~~~~~

.. figure:: images/B_y_heatmap.png
   :alt: 1D magnetic field over time from the Weibel instability demo
   :align: center
   :width: 80%

   Weibel instability magnetic field evolution.

.. code-block:: bash

   PyPIC3D --config demos/standard_yee/weibel/weibel.toml

Orszag-Tang Vortex
~~~~~~~~~~~~~~~~~~

.. figure:: images/Ez_ot_shot.png
   :alt: Out-of-plane electric field from the Orszag-Tang vortex demo
   :align: center
   :width: 80%

   Orszag-Tang vortex out-of-plane electric field.

.. code-block:: bash

   cd demos/standard_yee/ot_vortex
   python initial_conditions.py
   PyPIC3D --config orszag_tang.toml

Harris-Sheet Reconnection
~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   cd demos/standard_yee/reconnection_2d
   python initial_data.py
   PyPIC3D --config harris_current.toml
   python analyze_data.py

Collisions
----------

These demos use the binary and background MCC collisions described in
:doc:`collisions`. Run them from the repository root; outputs are written to
``outputs/``.

Two-Stream Instability with MCC
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. figure:: images/collisions_two_stream_mcc.png
   :alt: Two-stream instability with and without electron-neutral MCC collisions
   :align: center
   :width: 80%

   Electron-neutral collisions suppress the two-stream instability.

The same two-stream setup is run without and with electron-argon MCC
(``elastic`` and ``excitation``), then compared:

.. code-block:: bash

   PyPIC3D --config demos/collisions/two_stream_mcc/two_stream.toml
   PyPIC3D --config demos/collisions/two_stream_mcc/two_stream_mcc.toml
   python demos/collisions/two_stream_mcc/plot.py

MCC Maxwellianization
~~~~~~~~~~~~~~~~~~~~~

Argon ions with a uniform velocity distribution relax to the Maxwellian of a
300 K argon bath:

.. code-block:: bash

   python demos/collisions/mcc_maxwellian/mcc_maxwellian.py

Binary Relaxation
~~~~~~~~~~~~~~~~~

Electron-positron thermalization and two-species temperature equilibration
from binary collisions, compared with the Spitzer rate. ``--plot`` redraws the
figures from saved runs:

.. code-block:: bash

   python demos/collisions/binary_relaxation/binary_relaxation.py

Equilibration
~~~~~~~~~~~~~

Thermalization, electron-ion equilibration, Maxwellianization and relaxation in
a neutral bath, each compared with theory in one figure:

.. code-block:: bash

   python demos/collisions/equilibration/equilibration.py

Dark Sector
-----------

Both examples use ``solver = "dark_matter_yee"``. See :doc:`dark_photon` for
the field equations and the meaning of ``sin_chi`` and ``dark_mu``.

Dark Two-Stream Instability
~~~~~~~~~~~~~~~~~~~~~~~~~~~

A warm Maxwell--Proca two-stream instability in a 1D periodic box, with
``sin_chi = 0.3`` and ``dark_mu = 4``. The counter-streaming beams are neutral
in the visible sector, so the instability is driven through the mixing.

.. code-block:: bash

   cd demos/dark_matter/dark_two_stream
   python initial_data.py
   PyPIC3D --config dark_two_stream.toml

Dark Harris Reconnection
~~~~~~~~~~~~~~~~~~~~~~~~

An electron-positron Harris sheet whose reconnecting field is supplied
*entirely* through the dark sector. ``initial_data.py`` writes a dark vector
potential scaled by the inverse mixing, ``A' = -a_harris / sin_chi``, so that
the force shift ``-sin_chi * curl(A')`` reproduces the intended Harris field as
seen by the particles. The dark mass is set from the electron skin depth
(``dark_mu * d_e = 0.5``), and the z walls are conducting.

.. code-block:: bash

   cd demos/dark_matter/dark_reconnection_2d
   python initial_data.py
   PyPIC3D --config dark_harris.toml
   python analyze_data.py

``analyze_data.py`` compares the dark field, the ordinary field, and the
effective field ``B - sin_chi * dark_B`` that particles actually feel.

Static Metric
-------------

These use ``solver = "static_metric"`` with a prescribed chart. See the GR
Maxwell section of :doc:`solvers`.

Blandford-Znajek Monopole
~~~~~~~~~~~~~~~~~~~~~~~~~
.. figure:: images/bz_monopole.png
   :alt: Blandford-Znajek monopole
   :align: center
   :width: 100%

A monopole magnetosphere around a spinning Kerr black hole in
horizon-penetrating spherical Kerr-Schild coordinates, following Entity
Paper II (Section 4.5).

.. code-block:: bash

   cd demos/static_metric_relativity/bz_monopole
   python run_bz_monopole.py
   python plot_bz.py

The demo uses the general static-metric finite-difference field updates and
standard metric-weighted E/H interpolation. Set ``theta_start`` and
``theta_end`` in radians; defaults are 10 and 170 degrees.

Kerr Orbits
~~~~~~~~~~~

A single neutral particle orbiting in spherical Kerr-Schild coordinates at
``metric_spin = 0.995``, integrated with ``hybrid_boris_geodesic``. It is the
cheapest check that the geodesic push and the metric sampler agree.

.. code-block:: bash

   cd demos/static_metric_relativity/kerr_orbits
   python run_kerr_schild_orbit.py

The runner loads ``kerr_schild.toml`` from its own directory and takes no
arguments.

Wald Field and the Meissner Effect
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The Wald solution for a spinning black hole immersed in a uniform magnetic
field, used to exhibit black-hole flux expulsion at high spin.

.. code-block:: bash

   cd demos/static_metric_relativity/meisser_effect
   python run_wald.py
   python analyze_data.py

``run_wald.py`` reads ``wald_demo.toml`` from its own directory. That file
carries its own ``[physics]`` and ``[grid]`` tables rather than the usual
``[simulation_parameters]`` schema.

Dynamical Relativity
--------------------

Both the Cartesian and spherical Cartoon solvers require ``JAX_BSSN``.

.. code-block:: bash

   pip install -e '.[relativity]'

Run the initialization scripts listed for each demo before starting PyPIC3D. See
:doc:`dynamical_relativity` for the ``[metric]`` table these configurations
use.


Oppenheimer-Snyder Dust Collapse
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Neutral pressureless dust collapsing to a black hole on a 64^3 grid, with
1+log slicing, the Gamma driver, Sommerfeld gravitational faces and
``lapse_deleting`` enabled. It has a closed-form comparison solution.

.. code-block:: bash

   cd demos/dynamical_relativity/neutral_os_collapse
   python initial_metric.py
   python initial_data.py
   PyPIC3D --config os_collapse.toml
   python plot_central_lapse.py
   python plot_analytical_comparison.py

``plot_central_lapse.py`` tracks the collapse of the central lapse;
``plot_analytical_comparison.py`` compares the evolved radial metric against
the analytic OS solution.

Charged Stellar Collapse
~~~~~~~~~~~~~~~~~~~~~~~~

A uniform charged coordinate sphere with total charge ``Q = 0.2``, rest mass
``1`` and coordinate radius ``10``, in geometrized Gaussian units. Its
``initial_metric.py`` solves the discrete Hamiltonian constraint with a Newton
iteration and a Robin outer condition, rather than starting flat.

.. code-block:: bash

   cd demos/dynamical_relativity/charged_stellar_collapse
   python initial_metric.py
   python initial_data.py
   PyPIC3D --config charged_star.toml
   python plot_analytical_comparison.py


Spherically Symmetric Charged Collapse
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The spherical Cartoon solver evolves 108,000 charged dust shells on 4,000
radial cells to ``t/M = 80``. Initially the ADM mass is one, ``Q/M = 0.2``
and the surface areal radius is ``10 M``. The Newton–GMRES initial solve
matches two exterior conformal-factor values to Reissner–Nordström data.
The reported interior Hamiltonian norm excludes the last row, which is
replaced by the matching condition and reported separately. The evolution
uses ordinary 1+log slicing and a Sommerfeld outer boundary.

At each trial geometry, the initializer deposits the charge in each
shell and sums outward from zero enclosed charge at the origin. At each
positive radial face it sets :math:`r^2\mathcal{D}^x = Q_{\rm enclosed}`,
where :math:`\mathcal{D}^x` is the densitized displacement. The trial
field contributes to the Hamiltonian constraint through its electric energy.

.. code-block:: bash

   cd demos/dynamical_relativity/spherically_symmetric_charge_collapse
   python initial_data.py
   PyPIC3D --config charged_star.toml
   python plot_analytical_comparison.py

This demo enables ``lapse_deleting`` and uses Esirkepov current. Without
capture, spherical runs default to ``GR_direct_deposition``. The shared
Cartesian kernel deposits the trajectory current. Cartoon converts it to
a charge rate through each spherical face and divides by the face area.
Cartoon keeps the deposited radial current on the ray and uses spherical
interpolation to fill the transverse Yee faces. The physical motion is
limited to one cell along each Cartesian axis and in radius per PIC half-step.

The central puncture forms when the first physical center has low lapse
and positive shift divergence. A shell sharing its deposition anchor
transfers its signed charge to the origin. The initial particle dump and
step-zero diagnostics include the effects of startup capture. The dump
contains only survivors. Changes in net puncture charge between snapshots
400 steps apart only bracket capture. Opposite signs can cancel.

The comparison saves two maximum charge errors in ``diagnostics.json``.
Each must be at most :math:`2\times10^{-12}`.

* At each snapshot, compare active plus puncture plus escaped charge with
  the signed initial charge.
* For each shell, measure its change in charge plus the net outward charge
  transported through its faces (``shell_charge_error_max.txt``).

The driver records the larger shell error over the two PIC half-steps at
every step. At each snapshot, ``gauss_max.txt`` records the maximum absolute
value of the local spherical Gauss residual

.. math::

   G_i = \frac{4\pi}{\Delta V_i}
         \left[ (r^2\mathcal{D}^x)_{i+1/2} - (r^2\mathcal{D}^x)_{i-1/2} - Q_i \right].

Here :math:`Q_i` includes captured charge deposited in the shell and
:math:`\Delta V_i` is its coordinate volume. The comparison reports the
peak, final and capture interval values without a cutoff on finite Gauss
residuals. Earlier versions used Cartesian divergence for ``gauss_max``,
so those values are not directly comparable.

The comparison requires a resolved final apparent horizon and
reports the exterior metric error for ``R >= 3 M`` alongside late-time drift.
The Reissner–Nordström comparison assumes a stationary exterior.


Fully Relativistic Two-Stream
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A 1D periodic two-stream instability with the geometry evolving alongside it,
run with harmonic slicing, a frozen zero shift, periodic gravitational faces
and the matched GR current filter.

.. code-block:: bash

   cd demos/dynamical_relativity/full_relativistic_two_stream
   python initial_metric.py
   python initial_data.py
   PyPIC3D --config two_stream.toml
   python plot.py