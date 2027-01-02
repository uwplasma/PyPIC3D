Dynamical Relativity
====================

``solver = "dynamic_metric"`` evolves the spacetime geometry with BSSN numerical
relativity while PyPIC3D keeps particles, Maxwell evolution, and the
stress-energy projection. The plasma curves the spacetime, and the evolving
spacetime moves the plasma.

The BSSN equations are **not** part of this repository. They live in the
optional ``JAX_BSSN`` dependency:

.. code-block:: bash

   pip install -e '.[relativity]'

BSSN and EM use identical tile ownership; BSSN retains
wider local guards for its stencils and for the C-to-Yee geometry transfer.

Formulation
-----------

The evolved variables are the standard BSSN set, collocated on ``(C,C,C)``
nodes:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Symbol
     - Variable
   * - :math:`\tilde\gamma_{ij}`
     - ``conformal_metric``
   * - :math:`W`
     - ``conformal_factor``
   * - :math:`\tilde A_{ij}`
     - ``traceless_K``
   * - :math:`K`
     - ``trace_K``
   * - :math:`\tilde\Gamma^{i}`
     - ``conformal_connection``
   * - :math:`\alpha`
     - ``lapse``
   * - :math:`\beta^{i}`
     - ``shift``

The conformal factor convention is **W**, so the physical spatial metric is
:math:`\gamma_{ij}=\tilde\gamma_{ij}/W^{2}`. The extrinsic-curvature convention
is :math:`K_{ij}=-\tfrac{1}{2}\mathcal L_n\gamma_{ij}`.


Gauge conditions
~~~~~~~~~~~~~~~~

The ``gauge`` setting selects the lapse slicing condition.

.. math::

   \text{harmonic:}\quad \partial_t\alpha &= -\alpha^{2}K
     + \beta^{i}\partial_i\alpha, \\
   \text{1+log:}\quad \partial_t\alpha &= -2\alpha K
     + \beta^{i}\partial_i\alpha, \\
   \text{cosmological 1+log:}\quad \partial_t\alpha &= -2\alpha(K-\bar K)
     + \beta^{i}\partial_i\alpha.

Set ``gauge = "cosmological"`` in ``[metric]`` to select JAX_BSSN gauge 2.
At each Runge--Kutta stage, :math:`\bar K` is the proper-volume mean of
:math:`K` over the full domain, including all owned nodes in tiled runs.
For spherical Cartoon, PyPIC3D averages over the physical radial shells
before reconstructing Cartesian support. Each shell contributes its
coordinate volume :math:`4\pi(r_{\rm out}^3-r_{\rm in}^3)/3` times
:math:`\sqrt{\det\tilde\gamma}/W^3` using the stage metric and the
JAX_BSSN floor for :math:`W`. Parity ghosts carry no volume.
Spatially uniform :math:`K` therefore gives zero bulk slicing source.

The shift uses a single-variable Gamma driver:

.. math::

   \partial_t\beta^{i} = g\,\tilde\Gamma^{i}
     + \beta^{j}\partial_j\beta^{i} - \eta\,\beta^{i}.

Both add sixth-order Kreiss--Oliger dissipation with coefficient
:math:`\nu/64`, applied only on resolved axes. Setting ``zero_shift = true``
**freezes the supplied shift**; it does not replace it with zero, so a nonzero
initial shift stays nonzero and stays constant.

Time integration
~~~~~~~~~~~~~~~~

One macro step is PIC(``dt``/2), BSSN(``dt``), PIC(``dt``/2). The BSSN interval
uses RK4 with gauge callbacks and algebraic projection applied at every
intermediate stage, but the coupled Strang split is **second order** overall.
Each gravity stage resamples the particle geometry and recomputes the particle
stress from fixed midpoint positions and covariant momenta.

Selecting the metric
--------------------

The ``metric`` key under ``[simulation_parameters]`` chooses the spacetime
chart. It is distinct from the ``[metric]`` table described below.

.. list-table::
   :header-rows: 1
   :widths: 32 20 48

   * - ``metric``
     - Solver
     - Notes
   * - ``flat_cartesian``
     - either
     - default
   * - ``flat_cylindrical``
     - ``static_metric``
     -
   * - ``flat_spherical``
     - ``static_metric``
     -
   * - ``kerr_schild_cartesian``
     - ``static_metric``
     - uses ``metric_mass``, ``metric_spin``
   * - ``kerr_schild_spherical``
     - ``static_metric``
     - horizon-penetrating; uses ``metric_mass``, ``metric_spin``
   * - ``numerical``
     - ``dynamic_metric``
     - geometry comes from the evolved BSSN state

``metric_mass`` defaults to ``1.0`` and ``metric_spin`` to ``0.0``; both apply
only to the Kerr-Schild charts. Dynamical runs must use ``numerical`` or
``flat_cartesian``. Matched GR filtering requires ``flat_cartesian`` or
``numerical``.


Initial-data arrays
~~~~~~~~~~~~~~~~~~~

Each state entry is either a ``.npy`` filename or the literal ``false``:

.. code-block:: toml

   [metric]
   conformal_metric = "initial_data/conformal_metric.npy"
   conformal_factor = "initial_data/conformal_factor.npy"
   lapse = "initial_data/lapse.npy"
   # The momentarily static slice: these four are identically zero.
   traceless_K = false
   trace_K = false
   conformal_connection = false
   shift = false
   time = 0.0


Gauge and evolution controls
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 24 16 60

   * - Key
     - Default
     - Meaning
   * - ``gauge``
     - ``"harmonic"``
     - ``"harmonic"``, ``"1+log"``, or ``"cosmological"`` slicing
   * - ``zero_shift``
     - ``true``
     - boolean; freezes the supplied shift rather than zeroing it
   * - ``eta``
     - ``2.0``
     - Gamma-driver shift damping
   * - ``g``
     - ``0.75``
     - Gamma-driver source coefficient
   * - ``nu``
     - ``0.002``
     - sixth-order Kreiss--Oliger dissipation coefficient
   * - ``kappa``
     - ``0.0``
     - momentum-constraint damping
   * - ``mad_q``
     - ``1.0``
     - D4 weight in the MAD first/second derivatives
   * - ``time``
     - ``0.0``
     - initial coordinate time

Gauge values are strings here; the underlying numerical-relativity parameter is
an integer, but ``[metric]`` translates for you.

Gravitational boundaries
~~~~~~~~~~~~~~~~~~~~~~~~

``xl_bc``, ``xr_bc``, ``yl_bc``, ``yr_bc``, ``zl_bc`` and ``zr_bc`` accept
``"periodic"`` or ``"sommerfeld"``:

.. code-block:: toml

   xl_bc = "sommerfeld"
   xr_bc = "sommerfeld"
   yl_bc = "sommerfeld"
   yr_bc = "sommerfeld"
   zl_bc = "sommerfeld"
   zr_bc = "sommerfeld"

.. important::

   These six gravitational codes are **independent of the three
   electromagnetic** ``x_bc``/``y_bc``/``z_bc`` settings, and the numeric codes
   do not mean the same thing. Gravitational code ``1`` is Sommerfeld;
   electromagnetic code ``1`` is conducting.


Minimal configuration
---------------------

.. code-block:: toml

   [simulation_parameters]
   name = "collapse"
   solver = "dynamic_metric"
   metric = "numerical"
   output_dir = "outputs"

   Nx = 64
   Ny = 64
   Nz = 64
   x_min = -8.0
   x_max = 8.0
   y_min = -8.0
   y_max = 8.0
   z_min = -8.0
   z_max = 8.0

   [metric]
   conformal_metric = "initial_data/conformal_metric.npy"
   conformal_factor = "initial_data/conformal_factor.npy"
   lapse = "initial_data/lapse.npy"
   gauge = "1+log"
   zero_shift = false
   eta = 2.0
   g = 0.75
   nu = 0.002
   xl_bc = "sommerfeld"
   xr_bc = "sommerfeld"
   yl_bc = "sommerfeld"
   yr_bc = "sommerfeld"
   zl_bc = "sommerfeld"
   zr_bc = "sommerfeld"

   [particle1]
   name = "dust"
   N_particles = 100000

Normal particle blocks and evolved ``fieldN`` blocks may be added. Initial
fields are physical contravariant D/B at native Yee sites, and initial particle
momentum is covariant :math:`u_i` at the position time. Initialization performs
densitization and the leapfrog offset once.

Spherical Cartoon grid
~~~~~~~~~~~~~~~~~~~~~~

With ``solver = "dynamic_metric"``, omit ``cartoon`` for Cartesian evolution
(Python default ``None``). Set ``cartoon = "spherical"`` in ``[metric]`` for the
spherical Cartoon runner. When this is the only key in the table, the
initial geometry defaults to flat spacetime unless supplied separately.
For file-based initial data, add the key to the existing ``[metric]`` table.

For spherical Cartoon, specify exactly one of ``x_wind`` or
``x_max`` as the outer face radius :math:`R_{\max}`. Omit ``x_min``.
Parity across the origin fixes the inner face at :math:`r=0` and the first
cell center at :math:`\Delta r/2`, where :math:`\Delta r = R_{\max}/N_x`.

.. code-block:: toml

   [simulation_parameters]
   solver = "dynamic_metric"
   Nx = 24
   x_max = 2.4

   [metric]
   cartoon = "spherical"

Replacing ``x_max = 2.4`` with ``x_wind = 2.4`` gives the same grid.
The radial centers run from 0.05 to 2.35, and the transverse support
uses the same spacing of 0.1.

Initial histograms and openPMD particle dumps show the surviving shells
on the positive x axis. Both use the rotated momenta at :math:`t=0`,
before the leapfrog offset, whether or not ``lapse_deleting`` is enabled.

Diagnostics
-----------

Constraint norms are computed from synchronized common-time sources, printed at
``Initial`` and ``Final``, and appended at ``plotting_interval`` cadence:

- ``data/hamiltonian_l2.txt``
- ``data/momentum_l2.txt``

The electromagnetic constraints --- the densitized Gauss residual
:math:`\nabla\cdot D-4\pi\rho` and :math:`\nabla\cdot B` --- are reported
alongside them, using the retained synchronized ``B``. In spherical Cartoon,
``gauss_max.txt`` records the largest absolute local Gauss residual on the
physical shells. The electric flux uses the radial faces and the source
includes active shells and captured charge.


A generalization of the work energy theorem in curved spacetime is 
used to track the conservation of energy in the simulations (see 
equation 39 of Chabonov et al. 2021).


.. math::

    P_K &= \int_V \alpha K_{ij}S^{ij}\sqrt{\gamma}\,d^3x, \\
    P_\alpha &= -\int_V S^i\partial_i\alpha\sqrt{\gamma}\,d^3x, \\
    F_{\rm out} &= \oint_{\partial V}
      (\alpha S^i-\beta^i\rho)s_i\,dA, \\
    E(t) &= E(t=0) + \int_{t_0}^t(P_K+P_\alpha-F_{\rm out})\,dt'



Puncture detection and charge transfer
---------------------------------------

With ``lapse_deleting = true``, a puncture can form where
:math:`\alpha < \mathtt{lapse\_threshold}` and :math:`\partial_i\beta^i > 0`.
A zero shift cannot trigger detection. Once detected, a puncture persists
through a lapse rebound. Cartesian punctures move with :math:`-\beta^i`
and use up to ``max_punctures`` slots (default 16) on one tile and one device.

Spherical Cartoon enforces one slot fixed at the origin. Detection uses the
first physical center at :math:`r = \Delta r/2` and the reconstructed Cartesian
shift. The transverse derivatives supply the :math:`2\beta^r/r` term in
:math:`\partial_r\beta^r + 2\beta^r/r`.

Detection runs at startup, after preparing the gauge for the first PIC
half-step, and after the second half-step. Capture occurs at startup and
before and after each push when particle and puncture share a CIC or TSC
anchor. A puncture first detected at the end of a step can capture in the
next interval. Metric rephasing preserves the particle mask.

At startup the code corrects the initial displacement field once for the
change in charge distribution. During evolution the last Esirkepov trajectory
ends at the puncture. Previously captured charge contributes its own motion
current only when the puncture moves. The charge density in Gauss's law and
field output includes both surviving particles and punctures. See
:doc:`particles` for configuration.
