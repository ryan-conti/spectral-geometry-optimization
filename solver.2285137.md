[NbConvertApp] Converting notebook solver.ipynb to notebook
[IPKernelApp] WARNING | Kernel is running over TCP without encryption. All communication (including code and outputs) is sent in plain text and is susceptible to eavesdropping. Use IPC transport or launch with kernel manager-provisioned CurveZMQ keys to enable transport encryption.
/gpfs_common/share01/extremal/rjconti/spectral-geometry-optimization/spectral_geometry/multiplicity_aware_optimization.py:738: RuntimeWarning: Spectral subproblem CLARABEL: Solver 'CLARABEL' failed. Try another solver, or solve with verbose=True for more information.; retrying with SCS.
  progress_step = spectral_ascent_step(
/gpfs_common/share01/extremal/rjconti/spectral-geometry-optimization/spectral_geometry/multiplicity_aware_optimization.py:237: UserWarning: Solution may be inaccurate. Try another solver, adjusting the solver settings, or solve with verbose=True for more information.
  problem.solve(solver=solver, **options)
Traceback (most recent call last):
  File "<frozen runpy>", line 198, in _run_module_as_main
  File "<frozen runpy>", line 88, in _run_code
  File "/share/extremal/rjconti/spectral-env/lib/python3.12/site-packages/nbconvert/__main__.py", line 5, in <module>
    main()
  File "/share/extremal/rjconti/spectral-env/lib/python3.12/site-packages/jupyter_core/application.py", line 284, in launch_instance
    super().launch_instance(argv=argv, **kwargs)
  File "/share/extremal/rjconti/spectral-env/lib/python3.12/site-packages/traitlets/config/application.py", line 1080, in launch_instance
    app.start()
  File "/share/extremal/rjconti/spectral-env/lib/python3.12/site-packages/nbconvert/nbconvertapp.py", line 420, in start
    self.convert_notebooks()
  File "/share/extremal/rjconti/spectral-env/lib/python3.12/site-packages/nbconvert/nbconvertapp.py", line 597, in convert_notebooks
    self.convert_single_notebook(notebook_filename)
  File "/share/extremal/rjconti/spectral-env/lib/python3.12/site-packages/nbconvert/nbconvertapp.py", line 563, in convert_single_notebook
    output, resources = self.export_single_notebook(
                        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/share/extremal/rjconti/spectral-env/lib/python3.12/site-packages/nbconvert/nbconvertapp.py", line 487, in export_single_notebook
    output, resources = self.exporter.from_filename(
                        ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/share/extremal/rjconti/spectral-env/lib/python3.12/site-packages/nbconvert/exporters/exporter.py", line 201, in from_filename
    return self.from_file(f, resources=resources, **kw)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/share/extremal/rjconti/spectral-env/lib/python3.12/site-packages/nbconvert/exporters/exporter.py", line 220, in from_file
    return self.from_notebook_node(
           ^^^^^^^^^^^^^^^^^^^^^^^^
  File "/share/extremal/rjconti/spectral-env/lib/python3.12/site-packages/nbconvert/exporters/notebook.py", line 36, in from_notebook_node
    nb_copy, resources = super().from_notebook_node(nb, resources, **kw)
                         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/share/extremal/rjconti/spectral-env/lib/python3.12/site-packages/nbconvert/exporters/exporter.py", line 154, in from_notebook_node
    nb_copy, resources = self._preprocess(nb_copy, resources)
                         ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/share/extremal/rjconti/spectral-env/lib/python3.12/site-packages/nbconvert/exporters/exporter.py", line 353, in _preprocess
    nbc, resc = preprocessor(nbc, resc)
                ^^^^^^^^^^^^^^^^^^^^^^^
  File "/share/extremal/rjconti/spectral-env/lib/python3.12/site-packages/nbconvert/preprocessors/base.py", line 48, in __call__
    return self.preprocess(nb, resources)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/share/extremal/rjconti/spectral-env/lib/python3.12/site-packages/nbconvert/preprocessors/execute.py", line 103, in preprocess
    self.preprocess_cell(cell, resources, index)
  File "/share/extremal/rjconti/spectral-env/lib/python3.12/site-packages/nbconvert/preprocessors/execute.py", line 124, in preprocess_cell
    cell = self.execute_cell(cell, index, store_history=True)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/share/extremal/rjconti/spectral-env/lib/python3.12/site-packages/jupyter_core/utils/__init__.py", line 165, in wrapped
    return loop.run_until_complete(inner)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/share/extremal/rjconti/spectral-env/lib/python3.12/asyncio/base_events.py", line 691, in run_until_complete
    return future.result()
           ^^^^^^^^^^^^^^^
  File "/share/extremal/rjconti/spectral-env/lib/python3.12/site-packages/nbclient/client.py", line 1062, in async_execute_cell
    await self._check_raise_for_error(cell, cell_index, exec_reply)
  File "/share/extremal/rjconti/spectral-env/lib/python3.12/site-packages/nbclient/client.py", line 918, in _check_raise_for_error
    raise CellExecutionError.from_cell_and_msg(cell, exec_reply_content)
nbclient.exceptions.CellExecutionError: An error occurred while executing the following cell:
------------------
# Pass cold_start=False to retain checkpoints from a previous run.
b3_run_options = solver_run_options(3)
b3_surface = reconstruct_free_boundary_surface(
    b=3,
    L=1600,
    M=32,
    optimizer="discovery",
    final_stage_restarts=4,
    **b3_run_options,
)
b3_omega = b3_surface.omega

b3_cluster_spread = np.ptp(b3_surface.sigmas)
print(f"first eigenvalue cluster: {b3_surface.sigmas}")
print(f"eigenvalue spread: {b3_cluster_spread:.3e}")
print(f"relative eigenvalue spread: {b3_surface.relative_eigenvalue_spread:.3e}")
print(f"J(A): {b3_surface.J:.3e}")
print(f"maximum boundary sphere error: {b3_surface.boundary_sphere_error:.3e}")
print(f"objective components: {b3_surface.objective_components}")
print(f"Q eigenvalues: {b3_surface.metric_eigenvalues}")

plot_free_boundary_surface(
    b3_omega,
    b3_surface,
    "b=3 Minimal Surface",
)
------------------

----- stdout -----

******************************************************************************
This program contains Ipopt, a library for large-scale nonlinear optimization.
 Ipopt is released as open source code under the Eclipse Public License (EPL).
         For more information visit https://github.com/coin-or/Ipopt
******************************************************************************


******************************************************************************
This program contains Ipopt, a library for large-scale nonlinear optimization.
 Ipopt is released as open source code under the Eclipse Public License (EPL).
         For more information visit https://github.com/coin-or/Ipopt
******************************************************************************


******************************************************************************
This program contains Ipopt, a library for large-scale nonlinear optimization.
 Ipopt is released as open source code under the Eclipse Public License (EPL).
         For more information visit https://github.com/coin-or/Ipopt
******************************************************************************


******************************************************************************
This program contains Ipopt, a library for large-scale nonlinear optimization.
 Ipopt is released as open source code under the Eclipse Public License (EPL).
         For more information visit https://github.com/coin-or/Ipopt
******************************************************************************


******************************************************************************
This program contains Ipopt, a library for large-scale nonlinear optimization.
 Ipopt is released as open source code under the Eclipse Public License (EPL).
         For more information visit https://github.com/coin-or/Ipopt
******************************************************************************


******************************************************************************
This program contains Ipopt, a library for large-scale nonlinear optimization.
 Ipopt is released as open source code under the Eclipse Public License (EPL).
         For more information visit https://github.com/coin-or/Ipopt
******************************************************************************


******************************************************************************
This program contains Ipopt, a library for large-scale nonlinear optimization.
 Ipopt is released as open source code under the Eclipse Public License (EPL).
         For more information visit https://github.com/coin-or/Ipopt
******************************************************************************


******************************************************************************
This program contains Ipopt, a library for large-scale nonlinear optimization.
 Ipopt is released as open source code under the Eclipse Public License (EPL).
         For more information visit https://github.com/coin-or/Ipopt
******************************************************************************
----- stdout -----
Screened 32 candidates: 32 succeeded, 0 failed. Best normalized eigenvalue 9.749932.
Promoting 3 distinct basin(s): candidate 10 (center_ring, normalized eigenvalue 9.7499), candidate 9 (ring, normalized eigenvalue 9.7382), candidate 11 (ring, normalized eigenvalue 9.6534).
----- stdout -----

******************************************************************************
This program contains Ipopt, a library for large-scale nonlinear optimization.
 Ipopt is released as open source code under the Eclipse Public License (EPL).
         For more information visit https://github.com/coin-or/Ipopt
******************************************************************************


******************************************************************************
This program contains Ipopt, a library for large-scale nonlinear optimization.
 Ipopt is released as open source code under the Eclipse Public License (EPL).
         For more information visit https://github.com/coin-or/Ipopt
******************************************************************************


******************************************************************************
This program contains Ipopt, a library for large-scale nonlinear optimization.
 Ipopt is released as open source code under the Eclipse Public License (EPL).
         For more information visit https://github.com/coin-or/Ipopt
******************************************************************************
----- stderr -----
/gpfs_common/share01/extremal/rjconti/spectral-geometry-optimization/spectral_geometry/multiplicity_aware_optimization.py:738: RuntimeWarning: Spectral subproblem CLARABEL: Solver 'CLARABEL' failed. Try another solver, or solve with verbose=True for more information.; retrying with SCS.
  progress_step = spectral_ascent_step(
----- stderr -----
/gpfs_common/share01/extremal/rjconti/spectral-geometry-optimization/spectral_geometry/multiplicity_aware_optimization.py:237: UserWarning: Solution may be inaccurate. Try another solver, adjusting the solver settings, or solve with verbose=True for more information.
  problem.solve(solver=solver, **options)
----- stdout -----
Hybrid start 2/3 completed.
Hybrid start 1/3 completed.
Hybrid start 3/3 failed.
  SpectralSubproblemError during resolution-2: The spectral subproblem failed: CLARABEL: Solver 'CLARABEL' failed. Try another solver, or solve with verbose=True for more information.; SCS: primal/dual gap 3.892e-06 exceeds 1.000e-07
------------------

[31m---------------------------------------------------------------------------[39m
[31mRuntimeError[39m                              Traceback (most recent call last)
[36mCell[39m[36m [39m[32mIn[21][39m[32m, line 3[39m
[32m      1[39m [38;5;66;03m# Pass cold_start=False to retain checkpoints from a previous run.[39;00m
[32m      2[39m b3_run_options = solver_run_options([32m3[39m)
[32m----> [39m[32m3[39m b3_surface = reconstruct_free_boundary_surface(
[32m      4[39m     b=[32m3[39m,
[32m      5[39m     L=[32m1600[39m,
[32m      6[39m     M=[32m32[39m,

[36mFile [39m[32m/gpfs_common/share01/extremal/rjconti/spectral-geometry-optimization/spectral_geometry/reconstruction_optimization.py:702[39m, in [36mreconstruct_free_boundary_surface[39m[34m(b, L, M, dimension, boundary_points, radial_points, angular_points, cluster_tolerance, eigensolver, psd_fallback, psd_floor, angular_offset, num_starts, random_seed, num_density_coeffs, optimizer, parallel_workers, checkpoint_dir, resume, progress, initial_omega, resolution_schedule, presolver_maxiter, presolver_tolerance, handoff_cluster_tolerance, presolver_batch_size, sdp_maxiter, density_coefficient_schedule, density_samples, center_perturbation, radius_perturbation, density_perturbation, num_candidates, top_k, screening_L, screening_M, screening_maxiter, screening_tolerance, structural_asymmetry, basin_tolerance, presolve_feasibility_margin, final_stage_restarts)[39m
[32m    649[39m optimization_options = ExtremalOptimizationOptions(
[32m    650[39m     L=L,
[32m    651[39m     M=M,
[32m   (...)[39m[32m    681[39m     final_stage_restarts=final_stage_restarts,
[32m    682[39m )
[32m    683[39m reconstruction_options = ReconstructionOptions(
[32m    684[39m     L=L,
[32m    685[39m     M=M,
[32m   (...)[39m[32m    700[39m     angular_offset=angular_offset,
[32m    701[39m )
[32m--> [39m[32m702[39m [38;5;28;01mreturn[39;00m [30;43moptimize_and_reconstruct_free_boundary_surface[39;49m[30;43m([39;49m
[32m    703[39m [30;43m    [39;49m[30;43mb[39;49m[30;43m,[39;49m
[32m    704[39m [30;43m    [39;49m[30;43minitial_omega[39;49m[30;43m=[39;49m[30;43minitial_omega[39;49m[30;43m,[39;49m
[32m    705[39m [30;43m    [39;49m[30;43moptimization_options[39;49m[30;43m=[39;49m[30;43moptimization_options[39;49m[30;43m,[39;49m
[32m    706[39m [30;43m    [39;49m[30;43mreconstruction_options[39;49m[30;43m=[39;49m[30;43mreconstruction_options[39;49m[30;43m,[39;49m
[32m    707[39m [30;43m[39;49m[30;43m)[39;49m

[36mFile [39m[32m/gpfs_common/share01/extremal/rjconti/spectral-geometry-optimization/spectral_geometry/reconstruction_optimization.py:564[39m, in [36moptimize_and_reconstruct_free_boundary_surface[39m[34m(b, initial_omega, optimization_options, reconstruction_options)[39m
[32m    558[39m extremal_result = optimize_free_boundary_domain(
[32m    559[39m     b,
[32m    560[39m     initial_omega=initial_omega,
[32m    561[39m     options=optimization_options,
[32m    562[39m )
[32m    563[39m [38;5;28;01mif[39;00m [38;5;129;01mnot[39;00m extremal_result.success:
[32m--> [39m[32m564[39m     [38;5;28;01mraise[39;00m [38;5;167;01mRuntimeError[39;00m(
[32m    565[39m         [33m"[39m[33mExtremal Steklov optimization did not converge: [39m[33m"[39m
[32m    566[39m         [33mf[39m[33m"[39m[38;5;132;01m{[39;00mextremal_result.message[38;5;132;01m}[39;00m[33m"[39m
[32m    567[39m     )
[32m    568[39m [38;5;28;01mif[39;00m reconstruction_options [38;5;129;01mis[39;00m [38;5;28;01mNone[39;00m:
[32m    569[39m     boundary, radial, angular = _automatic_reconstruction_resolution(
[32m    570[39m         optimization_options.L, optimization_options.M
[32m    571[39m     )

[31mRuntimeError[39m: Extremal Steklov optimization did not converge: No hybrid start converged (0/3). Best run 1: Spectral step rejected or too small; nonsmooth optimality is not verified.

