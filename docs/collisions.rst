Collisions
==========

PyPIC3D has Monte Carlo background neutral and binary collisions implemented to model
a variety of collisional plasma phenomena. The function ``apply_collisions(...)`` loops
through the simulation's particles and updates their velocities accordingly.

Usage
-----

Collisions for a simulation can be specified in TOML files as follows for a previously
defined particle species (the MCC example is from the two-stream suppression demo):

.. code-block:: toml

   [collisions.ei]
   type = "binary"
   species = ["electrons", "ions"]  # two names collide the two species with each other (e-i)
   coulomb_log = 15.0

   [collisions.electron1_argon]
   type = "background_mcc"
   species = "electron1"
   background_density = 1.5e20
   background_temperature = 300.0
   background_mass = 6.6335209e-26
   [collisions.electron1_argon.elastic]
   cross_section = 1.0e-19
   [collisions.electron1_argon.excitation]
   energy = 11.5
   cross_section = [[0.0, 0.0], [11.5, 0.0], [11.5115, 2.0e-20], [1.0e4, 2.0e-20]]

You can also code ``run`` functions for Python files trying to replicate specific results,
as done in the ``binary_relaxation`` demo:

.. code-block:: python

   def run(temps, density, dt, steps, label, seed):
       """Collide an electron and a positron population in 8^3 cells with PyPIC3D.

       Args:
           temps (tuple[float, float]): Initial electron and positron temperatures (K).
           density (float): Number density of each species (m^-3).
           dt (float): Time step (s).
           steps (int): Number of collision steps.
           label (str): Name used in the progress printout.
           seed (int): Random seed for the initial velocities, positions and collisions.

       Returns:
           np.ndarray: Electron and positron temperatures (K), shape ``(steps + 1, 2)``.
       """
       keys = jax.random.split(jax.random.PRNGKey(seed), 4)
       u = jnp.stack([jnp.sqrt(KB * t / ME) * jax.random.normal(k, (N, 3)) for k, t in zip(keys, temps)])
       particles = TiledParticles(x=jax.random.uniform(keys[2], (1, 1, 1, 2, N, 3), maxval=CELLS), u=u[None, None, None],
                                  active=jnp.ones((1, 1, 1, 2, N), bool), key=keys[3])
       config = SpeciesConfig(charge=jnp.array([-E, E]), mass=jnp.array([ME, ME]), weight=jnp.full(2, density * CELLS**3 / N),
                              update_x=jnp.zeros((2, 3), bool))
       specs = (("binary", 0, 0, COULOMB_LOG), ("binary", 1, 1, COULOMB_LOG), ("binary", 0, 1, COULOMB_LOG))
       world = SimpleNamespace(dx=1.0, dy=1.0, dz=1.0, dt=dt, eps=EPS, kb=KB)
       step = jax.jit(lambda p: apply_collisions(p, config, SimpleNamespace(collisions=specs), world)[0])
       history = []
       for i in range(steps + 1):
           v = np.asarray(particles.u[0, 0, 0])
           history.append(ME * np.mean(np.sum((v - v.mean(1, keepdims=True)) ** 2, -1), -1) / (3 * KB))
           if i % max(steps // 5, 1) == 0:
               print(f"  {label} seed {seed}: step {i:4d}/{steps}  T = {history[-1][0]:8.1f} K, {history[-1][1]:8.1f} K", flush=True)
           if i < steps:
               particles = step(particles)
       return np.array(history)

Monte Carlo Neutral Collisions
------------------------------

These have been implemented based on Birdsall's paper on them from the 90s, which has also
been adapted to codes like WarpX. The algorithm is as follows:

1. Sample a gas atom velocity :math:`\mathbf{v}_n` for every particle from a Maxwellian
   at :math:`T_{gas}`.
2. Calculate collision parameters: the relative velocity, reduced mass, and energy

   .. math::

      \mathbf{g} = \mathbf{u} - \mathbf{v}_n, \qquad
      \mu = \frac{mM}{m + M}, \qquad
      E = \frac{1}{2}\mu|\mathbf{g}|^2.

3. Calculate the collision frequency of each process :math:`k`,

   .. math::

      \nu_k = n_{gas}\,\sigma_k(E)\,|\mathbf{g}|,

   where :math:`\sigma_k(E)` is interpolated from its cross-section table.
4. A particle collides with probability

   .. math::

      P = 1 - \exp(-\nu_{total}\,\Delta t).

5. Pick process :math:`k` with probability :math:`\nu_k / \nu_{total}`, using one random
   number against the cumulative rates.
6. Subtract the process's threshold energy (excitation, ionization) from the relative motion:

   .. math::

      |\mathbf{g}'| = \sqrt{|\mathbf{g}|^2 - 2E_{thr}/\mu}.

7. Update the velocity based on the process:

   - ``elastic`` / ``excitation``: isotropic scatter in the centre-of-mass frame,
     :math:`\mathbf{v} = \mathbf{v}_{cm} + \frac{M}{m+M}|\mathbf{g}'|\,\hat{\mathbf{n}}`
     with :math:`\hat{\mathbf{n}}` a random direction.
   - ``back``: reverse the relative velocity,
     :math:`\mathbf{v} = \mathbf{v}_{cm} - \frac{M}{m+M}\mathbf{g}`.
   - ``charge_exchange``: the particle takes the neutral's velocity,
     :math:`\mathbf{v} = \mathbf{v}_n`.
   - ``ionization``: the remaining energy is split equally between the scattered and the
     ejected electron (:math:`|\mathbf{g}'|/\sqrt{2}` each), both sent in random directions.
     A new electron and a new ion (moving at :math:`\mathbf{v}_n`) are created at the
     collision position.

8. Insert new particles. Ionization products go into free (inactive) slots of their species
   (``_insert``). If there are no free slots, the overflow flag is set.

There are two demos showcasing these Monte Carlo collisions: one of a two-stream instability
being suppressed and one of a uniform plasma relaxing to a Maxwellian.

.. figure:: images/collisions_mcc_maxwellian.png
   :alt: Argon ions relaxing to a 300 K Maxwellian through background MCC collisions
   :align: center
   :width: 80%

   ``mcc_maxwellian`` demo: a uniform (cube) ion velocity distribution relaxing to the
   Maxwellian of a 300 K argon bath, with its excess kurtosis and temperature against theory.

.. figure:: images/collisions_two_stream_mcc.png
   :alt: Two-stream instability with and without electron-neutral MCC collisions
   :align: center
   :width: 80%

   ``two_stream_mcc`` demo: electron-neutral collisions suppress the growth of the
   two-stream instability.

Binary Plasma Collisions
------------------------

These have been implemented based on the very popular Takizuka-Abe binary collision algorithm.
This is the way most PIC codes implement collisions within plasmas. The algorithm is as follows
for one tile and one species pair :math:`(a, b)`, where :math:`a = b` means intra-species:

1. Take species :math:`a`, or :math:`a` and :math:`b` together, and tag each particle by its
   species.
2. Compute each particle's cell index, :math:`\lfloor x / \Delta x \rfloor`.
3. Order the particles by active status, cell, species tag, and finally a random number. This
   groups each cell's particles together in random order, which is the random pairing.
4. Find where each cell's run of particles starts and count :math:`n_a` and :math:`n_b` in it.
5. Count the number of pairs per cell.

   - Intra-species: :math:`n/2` pairs. If :math:`n` is odd (and :math:`n \ge 3`), the last
     three particles collide pairwise (1-2, 2-3, 1-3) at half density. This is Takizuka-Abe's
     rule, so every particle collides.
   - Inter-species: :math:`\max(n_a, n_b)` pairs, so every particle in the larger group
     collides once. Particles of the smaller group are reused cyclically.

6. Compute the pair density :math:`n_{pair}`, where :math:`w` is the macro-particle weight
   and :math:`V` the cell volume.

   - Intra-species: :math:`n_{pair} = w\,n_a / V`, halved for the odd triplet.
   - Inter-species: :math:`n_{pair} = \max(w_a, w_b)\,n_a n_b / (n_{max} V)`.

7. Spread the pairs across all cells into "rounds". Within one round no particle appears twice,
   so a round's updates can be applied together.
8. For each round (``fori_loop``), for each pair :math:`(i, j)`:

   - Relative velocity :math:`\mathbf{g} = \mathbf{u}_i - \mathbf{u}_j`.
   - Scattering parameter :math:`s = 2\langle\delta^2\rangle`, with

     .. math::

        \langle\delta^2\rangle = \frac{q_a^2 q_b^2\, n_{pair} \ln\Lambda\, \Delta t}
        {8\pi\varepsilon_0^2 \mu^2 |\mathbf{g}|^3}, \qquad
        \mu = \frac{m_a m_b}{m_a + m_b}.

   - Draw :math:`\cos\theta` from Nanbu's distribution (``_nanbu_cos``), using Perez's fit.
   - Rotate :math:`\mathbf{g}` by :math:`\theta` about itself, with a random azimuth
     :math:`\phi` (``_rotate``). :math:`|\mathbf{g}|` stays the same.
   - With :math:`\Delta\mathbf{g} = \mathbf{g}' - \mathbf{g}`, update

     .. math::

        \mathbf{u}_i \mathrel{+}= \frac{m_b}{m_a + m_b}\Delta\mathbf{g}, \qquad
        \mathbf{u}_j \mathrel{-}= \frac{m_a}{m_a + m_b}\Delta\mathbf{g}.

     This conserves momentum and energy exactly.
   - Weight correction: if the weights differ, update particle :math:`i` only with probability
     :math:`w_b / w_{max}`, and :math:`j` only with probability :math:`w_a / w_{max}`.
     Conservation then holds on average.
   - Write the new velocities back to the species slots.

There are two demo files in the repository showcasing binary collisions for the same phenomena
of temperature equilibration but at different time scales.

.. figure:: images/collisions_binary_thermalization.png
   :alt: Electron-positron temperature relaxation compared with the Spitzer rate
   :align: center
   :width: 100%

   ``binary_relaxation`` demo: electron-positron thermalization over the first
   :math:`20\,\omega_{pe}^{-1}`, with the fitted relaxation rate of :math:`|T_e - T_p|`
   compared with the Spitzer rate.

.. figure:: images/collisions_binary_equilibration.png
   :alt: Binary-collision temperature equilibration of two species compared with WarpX and Spitzer theory
   :align: center
   :width: 80%

   ``binary_relaxation`` demo: temperature equilibration of two equal-mass species. The WarpX
   points were run separately with identical inputs; the demo itself only needs PyPIC3D.

References
----------

Birdsall, C. K. (1991). Particle-in-cell charged-particle simulations, plus Monte
Carlo collisions with neutral atoms, PIC-MCC. *IEEE Transactions on Plasma
Science*, 19(2), 65-85. 

Nanbu, K. (1997). Theory of cumulative small-angle collisions in plasmas.
*Physical Review E*, 55(4), 4642-4652. 

Perez, F., Gremillet, L., Decoster, A., Drouin, M., & Lefebvre, E. (2012).
Improved modeling of relativistic collisions and collisional ionization in
particle-in-cell codes. *Physics of Plasmas*, 19(8), 083104. 

Takizuka, T., & Abe, H. (1977). A binary collision model for plasma simulation
with a particle code. *Journal of Computational Physics*, 25(3), 205-219. 
