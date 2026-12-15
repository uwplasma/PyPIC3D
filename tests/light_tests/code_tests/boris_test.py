from tests.support.boris_runtime_fixtures import (
    D_FIELD_LOCATIONS,
    gather_shape_orders,
    higuera_cary_single_particle,
    interpolate_field_to_particles,
    jax,
    jnp,
    kernel_parameters,
    unittest,
)


class TestBorisMethods(unittest.TestCase):

    def setUp(self):
        self.q = 1.0
        self.m = 1.0
        self.x = jnp.array([0.0])
        self.y = jnp.array([0.0])
        self.z = jnp.array([0.0])
        # single particle at the origin

        self.vx = jnp.array([1.0])
        self.vy = jnp.array([0.0])
        self.vz = jnp.array([0.0])
        # single particle moving in the x direction

        self.Ex = jnp.zeros( (5, 5, 5) )
        self.Ey = jnp.zeros( (5, 5, 5) )
        self.Ez = jnp.zeros( (5, 5, 5) )
        self.Bx = jnp.zeros( (5, 5, 5) )
        self.By = jnp.zeros( (5, 5, 5) )
        self.Bz = jnp.ones( (5, 5, 5) )
        # grid of 5x5x5 with a uniform magnetic field in the z direction

        self.grid = jnp.arange(-1/2, 1/2, (1/5)), jnp.arange(-1/2, 1/2, (1/5)), jnp.arange(-1/2, 1/2, (1/5))
        self.staggered_grid = jnp.arange(-1/2 + (1/5)/2, 1/2 + (1/5)/2, (1/5)), jnp.arange(-1/2 + (1/5)/2, 1/2 + (1/5)/2, (1/5)), jnp.arange(-1/2 + (1/5)/2, 1/2 + (1/5)/2, (1/5))
        self.dt = 0.1
        # grid and staggered grid for a 5x5x5 grid with a spacing of 1/5 and a timestep of 0.1
        _, self.dynamic_parameters = kernel_parameters(C=10.0)

    def test_interpolate_field_to_particles_with_ghost_cells_on_reduced_axes(self):

        # this test checks if interpolating a constant field 
        # returns the same value for all particles regardless 
        # of their position.

        field = jnp.full((6, 3, 3), 7.0)
        x = jnp.array([-0.25, 0.0, 0.25])
        y = jnp.zeros_like(x)
        z = jnp.zeros_like(x)
        # three particles along the x-axis at y=0, z=0

        grid = (
            jnp.linspace(-0.5, 0.5, 6),
            jnp.array([-1.0, 0.0, 1.0]),
            jnp.array([-1.0, 0.0, 1.0]),
        )

        interpolated = interpolate_field_to_particles(
            field,
            x,
            y,
            z,
            grid,
            shape_factor=2,
            ghost_cells=True,
        )
        # interpolate the field to the particle positions

        self.assertTrue(jnp.allclose(interpolated, 7.0))
        # ensure that the interpolated values are all equal
        # to 7.0

    def test_interpolate_field_to_particles_accepts_explicit_active_axes(self):

        # this test checks if the interpolation function recognizes the active axes 
        # parameter and correctly ignores the inactive axes

        field = jnp.zeros((7, 5, 5))
        field = field.at[:, 2, 2].set(jnp.linspace(1.0, 2.0, 7))
        field = field.at[:, 1, 2].set(100.0)
        field = field.at[:, 3, 2].set(-50.0)
        field = field.at[:, 2, 1].set(25.0)
        field = field.at[:, 2, 3].set(-10.0)
        # make a dummpy field that varies along the x axis
        # and has some noise along the y and z axes

        x = jnp.array([-0.25, 0.0, 0.25])
        y = jnp.zeros_like(x)
        z = jnp.zeros_like(x)
        # define 3 different particle positions along the x axis
        # with y=0 and z=0

        grid = (
            jnp.linspace(-0.5, 0.5, 7),
            jnp.linspace(-1.0, 1.0, 5),
            jnp.linspace(-1.0, 1.0, 5),
        )

        interpolated = interpolate_field_to_particles(
            field,
            x,
            y,
            z,
            grid,
            shape_factor=2,
            ghost_cells=True,
            active_axes=(True, False, False),
            inactive_axis_indices=(None, 2, 2),
        )
        # first interpolate the field to the particle positions using the 
        # active_axes parameter to specify that only the x axis is active

        reference = interpolate_field_to_particles(
            field[:, 2:3, 2:3],
            x,
            y,
            z,
            (grid[0], grid[1][2:3], grid[2][2:3]),
            shape_factor=2,
            ghost_cells=False,
        )
        # then interpolate the field to the particle positions using a 
        # dummy axis length of 1 for the y and z axes, which should give 
        # the same result as the previous interpolation

        self.assertTrue(jnp.allclose(interpolated, reference, rtol=1.0e-12, atol=1.0e-12))
        # ensure that the two interpolated results are equal

    def test_interpolate_field_to_particles_preserves_trailing_tensor_axes(self):

        # check that interpolating a tensor field doesn't mess up the 
        # axes of the arrays.

        x_grid = jnp.linspace(-1.0, 1.0, 7)
        y_grid = jnp.linspace(-1.0, 1.0, 6)
        z_grid = jnp.linspace(-1.0, 1.0, 5)
        X, Y, Z = jnp.meshgrid(x_grid, y_grid, z_grid, indexing="ij")
        scalar_field = 0.5 * X - 0.25 * Y + 0.75 * Z
        # define a test scalar field that varies linearly in space

        component_scale = jnp.arange(1.0, 10.0).reshape((3, 3))
        component_offset = jnp.arange(9.0).reshape((3, 3))
        tensor_field = (
            scalar_field[..., jnp.newaxis, jnp.newaxis] * component_scale
            + component_offset
        )
        # make a tensor field by defined a linearly scaling 
        # and offsetting of the scalar field by a 3x3 matrix

        x = jnp.asarray((-0.37, 0.18, 0.61))
        y = jnp.asarray((0.22, -0.44, 0.31))
        z = jnp.asarray((-0.15, 0.29, -0.52))
        grid = (x_grid, y_grid, z_grid)

        for shape_factor in (1, 2):
            with self.subTest(shape_factor=shape_factor):
                sampled_scalar = interpolate_field_to_particles(
                    scalar_field,
                    x,
                    y,
                    z,
                    grid,
                    shape_factor,
                )
                # interpolate the scalar field to the particle positions
                sampled_tensor = interpolate_field_to_particles(
                    tensor_field,
                    x,
                    y,
                    z,
                    grid,
                    shape_factor,
                )
                # interpolate the tensor field to the particle positions

                expected_tensor = (
                    sampled_scalar[..., jnp.newaxis, jnp.newaxis] * component_scale
                    + component_offset
                )
                # compute the expected tensor using the interpolated scalar field
                # and the same scaling and offsetting as before

                self.assertEqual(sampled_tensor.shape, (x.size, 3, 3))
                self.assertTrue(
                    jnp.allclose(
                        sampled_tensor,
                        expected_tensor,
                        rtol=1.0e-12,
                        atol=1.0e-13,
                    )
                )
                # ensure that the sampled tensor matches the expected tensor
                # thus confirming that the interpolation doesn't break the shape 
                # or order of the tensor field axes

    def test_gather_shape_orders_follows_the_deposition_scheme(self):

        # The interpolation uses different shape orders along 
        # different axes depending on the deposition scheme to
        # conserved energy. This test checks that the gather_shape_orders
        # picks the correct shape orders for each deposition scheme.

        static_parameters, _ = kernel_parameters(shape_factor=2)
        Ex_location = D_FIELD_LOCATIONS[0]
        # makes the parameters for a quadratic shape factor

        # only Esirkepov deposition has the reduced-order gather as its adjoint
        for current_deposition in ("direct", "GR_direct"):
            with self.subTest(current_deposition=current_deposition):
                parameters = static_parameters._replace(current_deposition=current_deposition)
                self.assertEqual(gather_shape_orders(Ex_location, parameters), 2)
        # the other deposition schemes have the same order for gather and scatter
        # check that the gather_shape_orders returns the quadratic order for the other
        # deposition schemes

        esirkepov = static_parameters._replace(current_deposition="esirkepov")
        self.assertEqual(gather_shape_orders(Ex_location, esirkepov), (1, 2, 2))
        # pick the esirkepov deposition scheme and check the gather_shape_orders
        # returns the correct shape orders for each axis, which is 
        # (1, 2, 2) for the x, y, and z axes.

    def test_interpolate_field_to_particles_accepts_per_axis_shape_orders(self):

        # This test checks that the interpolation function uses per axis shape
        # orders correctly, and that it reproduces a linear field exactly

        grid_axis = jnp.linspace(-1.0, 1.0, 9)
        X, Y, Z = jnp.meshgrid(grid_axis, grid_axis, grid_axis, indexing="ij")
        field = 0.5 * X - 0.25 * Y + 0.75 * Z
        grid = (grid_axis, grid_axis, grid_axis)
        # define a linear field on a 9x9x9 grid

        x = jnp.asarray((0.1, -0.4))
        y = jnp.asarray((0.2, 0.3))
        z = jnp.asarray((-0.1, 0.05))
        exact = 0.5 * x - 0.25 * y + 0.75 * z
        # define two particle positions and compute the exact field values at those positions

        # a uniform order reproduces the linear field exactly, on either spelling
        for shape_factor in (1, 2):
            with self.subTest(shape_factor=shape_factor):
                for spelling in (shape_factor, (shape_factor,) * 3):
                    sampled = interpolate_field_to_particles(field, x, y, z, grid, spelling)
                    self.assertTrue(jnp.allclose(sampled, exact, rtol=1.0e-12, atol=1.0e-13))
                    # confirm the interpolated values exactly match the expected values for 
                    # uniform shape orders of 1 and 2, and for both the single integer and
                    # tuple of integers spelling.

        # order 0 on x snaps that axis to its nearest node and leaves y, z linear
        nearest_x = jnp.round((x - grid_axis[0]) / (grid_axis[1] - grid_axis[0]))
        snapped = grid_axis[0] + nearest_x * (grid_axis[1] - grid_axis[0])
        sampled = interpolate_field_to_particles(field, x, y, z, grid, (0, 1, 1))
        # use a 0th order (nearest grid point) interpolation along the x axis, and 
        # linear interpolation along the y and z axes.

        self.assertTrue(
            jnp.allclose(
                sampled,
                0.5 * snapped - 0.25 * y + 0.75 * z,
                rtol=1.0e-12,
                atol=1.0e-13,
            )
        )
        # confirm the interpolated values match the expected values for the mixed order
        # interpolation, x axis: 0th order, y axis: 1st order, z axis: 1st order.

    def test_higuera_cary_vectorizes_with_per_particle_charge_and_mass(self):

        # This is a basic higuera cary pusher test that simply 
        # checks that particles with no magnetic field 
        higuera_cary_vmap = jax.vmap(
            higuera_cary_single_particle,
            in_axes=(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, None, None),
        )

        charges = jnp.array([1.0, 2.0])
        masses = jnp.array([1.0, 1.0])
        # charge and mass for two particles
        vx = jnp.array([0.0, 0.0])
        vy = jnp.array([0.0, 0.0])
        vz = jnp.array([0.0, 0.0])
        # initial velocities of two particles, both at rest
        efield_atx = jnp.array([1.0, 1.0])
        efield_aty = jnp.array([0.0, 0.0])
        efield_atz = jnp.array([0.0, 0.0])
        # electric field at the two particle positions, both experiencing the same field
        bfield_atx = jnp.array([0.0, 0.0])
        bfield_aty = jnp.array([0.0, 0.0])
        bfield_atz = jnp.array([0.0, 0.0])
        # magnetic field at the two particle positions, both experiencing no magnetic field


        newvx, newvy, newvz = higuera_cary_vmap(
            vx,
            vy,
            vz,
            efield_atx,
            efield_aty,
            efield_atz,
            bfield_atx,
            bfield_aty,
            bfield_atz,
            charges,
            masses,
            0.1,
            self.dynamic_parameters,
        )
        # higuera cary pusher is vectorized over the two particles

        self.assertEqual(newvx.shape, (2,))
        # check the shape of the new velocity arrays is unchanged
        self.assertGreater(newvx[1], newvx[0])
        # check that the second particle has a greater x velocity
        # than the first particle
        self.assertTrue(jnp.allclose(newvy, jnp.zeros(2)))
        self.assertTrue(jnp.allclose(newvz, jnp.zeros(2)))
        # check the z and y velocity of both particles is still zero


if __name__ == "__main__":
    unittest.main()
