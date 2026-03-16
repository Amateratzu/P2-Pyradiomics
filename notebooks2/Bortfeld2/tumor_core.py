import numpy as np
from skimage import measure
from scipy.ndimage import gaussian_filter

# For P1_Deterministic
## Functions
def simulate_tumor_1d_spherical(D, rho, days_to_capture, initial_radius=10.0, U_MAX=1.0):
    """1D radial Fisher-KPP with spherical symmetry."""
    dr = 0.1
    r_max = 75.0
    r = np.arange(0, r_max, dr)

    # Stable FTCS time-step for 1D spherical update
    dt_1d = (dr**2) / (3 * D)

    u = np.where(r <= initial_radius, U_MAX, 0.0)
    results = {0: u.copy()}

    current_time = 0.0
    max_day = max(days_to_capture)

    while current_time <= max_day:
        u_new = u.copy()

        d2u_dr2 = (u[2:] - 2 * u[1:-1] + u[:-2]) / (dr**2)
        du_dr = (u[2:] - u[:-2]) / (2 * dr)
        laplacian = d2u_dr2 + (2 / r[1:-1]) * du_dr

        reaction = rho * u[1:-1] * (1 - u[1:-1] / U_MAX)
        u_new[1:-1] = u[1:-1] + dt_1d * (D * laplacian + reaction)

        d2u_dr2_center = (2 * u[1] - 2 * u[0]) / (dr**2)
        u_new[0] = u[0] + dt_1d * (D * 3 * d2u_dr2_center + rho * u[0] * (1 - u[0] / U_MAX))
        u_new[-1] = u_new[-2]

        u = u_new
        current_time += dt_1d

        for day in days_to_capture:
            if day != 0 and abs(current_time - day) < dt_1d / 2:
                results[day] = u.copy()

    return r, results
def get_2d_timestep(dx, dy, D):
    """Stable time-step for 2D FTCS diffusion-reaction."""
    return (min(dx, dy) ** 2) / (5 * D)


def get_3d_timestep(dx, dy, dz, D):
    """Conservative stable time-step for 3D FTCS diffusion-reaction."""
    return (min(dx, dy, dz) ** 2) / (7 * D)

def create_gtv_2d(nx, ny, dx, dy, initial_radius=10.0, U_MAX=1.0):
    """Create circular initial condition centered in physical coordinates."""
    x = (np.arange(nx) - (nx - 1) / 2) * dx
    y = (np.arange(ny) - (ny - 1) / 2) * dy
    XX, YY = np.meshgrid(x, y, indexing="ij")
    return np.where(XX**2 + YY**2 <= initial_radius**2, U_MAX, 0.0)

def simulate_2d_cartesian(u_initial, D, rho, dx, dy, dt, days_to_capture, U_MAX=1.0):
    """2D Cartesian Fisher-KPP with 9-point Laplacian and robust day capture."""
    u = u_initial.copy()
    sorted_days = sorted(days_to_capture)
    max_day = sorted_days[-1]
    time_steps = int(np.ceil(max_day / dt)) + 5

    results = {}
    if 0 in sorted_days:
        results[0] = u.copy()

    capture_idx = 1 if sorted_days[0] == 0 else 0

    for n in range(1, time_steps + 1):
        if capture_idx >= len(sorted_days):
            break

        u_c = u[1:-1, 1:-1]
        u_n, u_s = u[0:-2, 1:-1], u[2:, 1:-1]
        u_w, u_e = u[1:-1, 0:-2], u[1:-1, 2:]
        u_nw, u_ne = u[0:-2, 0:-2], u[0:-2, 2:]
        u_sw, u_se = u[2:, 0:-2], u[2:, 2:]

        laplacian = (
            4 * (u_n + u_s + u_w + u_e)
            + (u_nw + u_ne + u_sw + u_se)
            - 20 * u_c
        ) / (6 * dx**2)

        diffusion = D * laplacian
        reaction = rho * u_c * (1 - u_c / U_MAX)
        u[1:-1, 1:-1] = u_c + dt * (diffusion + reaction)

        current_time = n * dt
        target_day = sorted_days[capture_idx]
        if current_time >= target_day - (dt / 10):
            results[target_day] = u.copy()
            capture_idx += 1

    return results


# For P2_Stochastic
## Unified Functions
def grid_extent_centered(nx, ny, dx, dy, node_based=True):
    """Return imshow/contour extent centered at (0,0)."""
    lx = (nx - 1) * dx if node_based else nx * dx
    ly = (ny - 1) * dy if node_based else ny * dy
    return [-lx / 2, lx / 2, -ly / 2, ly / 2]

def init_1d_profile(x, radius_mm, umax=1.0):
    return np.where(x <= radius_mm, umax, 0.0)


def init_2d_disk_from_coords(xx, yy, radius_mm, umax=1.0):
    return np.where(xx**2 + yy**2 <= radius_mm**2, umax, 0.0)


def init_3d_sphere_from_coords(xx, yy, zz, radius_mm, umax=1.0):
    return np.where(xx**2 + yy**2 + zz**2 <= radius_mm**2, umax, 0.0)


def laplacian_1d(u, dx):
    lap = (np.roll(u, -1) + np.roll(u, 1) - 2 * u) / (dx**2)
    # Neumann at left (symmetry), Dirichlet-like at right
    lap[0] = (2 * u[1] - 2 * u[0]) / (dx**2)
    lap[-1] = 0.0
    return lap


def laplacian_2d_dirichlet(u, dx):
    u_top, u_bottom = np.roll(u, -1, axis=0), np.roll(u, 1, axis=0)
    u_left, u_right = np.roll(u, -1, axis=1), np.roll(u, 1, axis=1)

    # Keep border fixed using edge values
    u_top[-1, :], u_bottom[0, :] = u[-1, :], u[0, :]
    u_left[:, -1], u_right[:, 0] = u[:, -1], u[:, 0]

    return (u_top + u_bottom + u_left + u_right - 4 * u) / (dx**2)


def laplacian_3d_dirichlet(u, dx):
    u_xp, u_xm = np.roll(u, -1, axis=0), np.roll(u, 1, axis=0)
    u_yp, u_ym = np.roll(u, -1, axis=1), np.roll(u, 1, axis=1)
    u_zp, u_zm = np.roll(u, -1, axis=2), np.roll(u, 1, axis=2)

    # Keep border fixed using edge values (same idea as 2D version)
    u_xp[-1, :, :], u_xm[0, :, :] = u[-1, :, :], u[0, :, :]
    u_yp[:, -1, :], u_ym[:, 0, :] = u[:, -1, :], u[:, 0, :]
    u_zp[:, :, -1], u_zm[:, :, 0] = u[:, :, -1], u[:, :, 0]

    return (u_xp + u_xm + u_yp + u_ym + u_zp + u_zm - 6 * u) / (dx**2)


def make_env_noise_1d(n, dx, corr_len_mm=6.0, seed=17):
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, 1, n)
    noise = gaussian_filter(noise, sigma=corr_len_mm / dx)
    return noise / np.std(noise)


def make_env_noise_2d(ny, nx, dx, corr_len_mm=6.0, seed=17):
    rng = np.random.default_rng(seed + 1)
    noise = rng.normal(0, 1, (ny, nx))
    noise = gaussian_filter(noise, sigma=corr_len_mm / dx)
    return noise / np.std(noise)


def make_env_noise_3d(nz, ny, nx, dx, corr_len_mm=6.0, seed=17, seed_offset=2):
    rng = np.random.default_rng(seed + seed_offset)
    noise = rng.normal(0, 1, (nz, ny, nx))
    noise = gaussian_filter(noise, sigma=corr_len_mm / dx)
    return noise / np.std(noise)

def simulate_1d_all(x_1d, save_days, steps, dt, dx, D, rho, umax, sigma_demo, sigma_env, r_GTV, seed=17):
    u_det = init_1d_profile(x_1d, r_GTV, umax=umax)
    u_demo = u_det.copy()
    u_env = u_det.copy()

    env_noise_1d = make_env_noise_1d(len(x_1d), dx, corr_len_mm=6.0, seed=seed)

    results = {
        "det": {0: u_det.copy()},
        "demo": {0: u_demo.copy()},
        "env": {0: u_env.copy()},
    }

    for step in range(1, steps + 1):
        current_day = step * dt

        # Deterministic
        u_det += dt * (D * laplacian_1d(u_det, dx) + rho * u_det * (1 - u_det / umax))

        # Demographic noise
        noise_demo = (
            sigma_demo
            * np.sqrt(np.abs(u_demo * (1 - u_demo / umax)))
            * np.random.normal(0, 1, len(x_1d))
            * np.sqrt(dt)
        )
        u_demo += dt * (D * laplacian_1d(u_demo, dx) + rho * u_demo * (1 - u_demo / umax)) + noise_demo
        u_demo = np.clip(u_demo, 0, umax)

        # Environmental noise in rho
        local_rho_1d = np.maximum(rho + sigma_env * env_noise_1d, 0.0)
        u_env += dt * (D * laplacian_1d(u_env, dx) + local_rho_1d * u_env * (1 - u_env / umax))
        u_env = np.clip(u_env, 0, umax)

        if abs(current_day - round(current_day)) < 1e-5:
            day_int = int(round(current_day))
            if day_int in save_days:
                results["det"][day_int] = u_det.copy()
                results["demo"][day_int] = u_demo.copy()
                results["env"][day_int] = u_env.copy()

    return results, env_noise_1d


def simulate_2d_all(xx, yy, save_days, steps, dt, dx, D, rho, umax, sigma_demo, sigma_env, r_GTV, seed=17):
    u_det = init_2d_disk_from_coords(xx, yy, r_GTV, umax=umax)
    u_demo = u_det.copy()
    u_env = u_det.copy()

    env_noise_2d = make_env_noise_2d(u_det.shape[0], u_det.shape[1], dx, corr_len_mm=6.0, seed=seed)

    results = {
        "det": {0: u_det.copy()},
        "demo": {0: u_demo.copy()},
        "env": {0: u_env.copy()},
    }

    for step in range(1, steps + 1):
        current_day = step * dt

        # Deterministic
        u_det += dt * (D * laplacian_2d_dirichlet(u_det, dx) + rho * u_det * (1 - u_det / umax))
        u_det = np.clip(u_det, 0, umax)

        # Demographic noise
        noise_demo = (
            sigma_demo
            * np.sqrt(np.abs(u_demo * (1 - u_demo / umax)))
            * np.random.normal(0, 1, u_demo.shape)
            * np.sqrt(dt)
        )
        u_demo += dt * (D * laplacian_2d_dirichlet(u_demo, dx) + rho * u_demo * (1 - u_demo / umax)) + noise_demo
        u_demo = np.clip(u_demo, 0, umax)

        # Environmental noise in rho
        local_rho_2d = np.maximum(rho + sigma_env * env_noise_2d, 0.0)
        u_env += dt * (D * laplacian_2d_dirichlet(u_env, dx) + local_rho_2d * u_env * (1 - u_env / umax))
        u_env = np.clip(u_env, 0, umax)

        if abs(current_day - round(current_day)) < 1e-5:
            day_int = int(round(current_day))
            if day_int in save_days:
                results["det"][day_int] = u_det.copy()
                results["demo"][day_int] = u_demo.copy()
                results["env"][day_int] = u_env.copy()

    return results, env_noise_2d


def simulate_3d_all(xx, yy, zz, save_days, steps, dt, dx, D, rho,
    umax,
    sigma_demo,
    sigma_env,
    r_GTV,
    seed=17,
    corr_len_mm=6.0,
    run_det=True,
    run_demo=True,
    run_env=True,
    env_seed_offset=2,
):
    if not (run_det or run_demo or run_env):
        raise ValueError("At least one mode must be enabled: run_det, run_demo, or run_env.")

    u0 = init_3d_sphere_from_coords(xx, yy, zz, r_GTV, umax=umax)

    u_det = u0.copy() if run_det else None
    u_demo = u0.copy() if run_demo else None
    u_env = u0.copy() if run_env else None

    env_noise_3d = None
    if run_env:
        env_noise_3d = make_env_noise_3d(
            u0.shape[0],
            u0.shape[1],
            u0.shape[2],
            dx,
            corr_len_mm=corr_len_mm,
            seed=seed,
            seed_offset=env_seed_offset,
        )

    results = {}
    if run_det:
        results["det"] = {0: u_det.copy()}
    if run_demo:
        results["demo"] = {0: u_demo.copy()}
    if run_env:
        results["env"] = {0: u_env.copy()}

    for step in range(1, steps + 1):
        current_day = step * dt

        # Deterministic
        if run_det:
            u_det += dt * (D * laplacian_3d_dirichlet(u_det, dx) + rho * u_det * (1 - u_det / umax))
            u_det = np.clip(u_det, 0, umax)

        # Demographic noise
        if run_demo:
            noise_demo = (
                sigma_demo
                * np.sqrt(np.abs(u_demo * (1 - u_demo / umax)))
                * np.random.normal(0, 1, u_demo.shape)
                * np.sqrt(dt)
            )
            u_demo += dt * (D * laplacian_3d_dirichlet(u_demo, dx) + rho * u_demo * (1 - u_demo / umax)) + noise_demo
            u_demo = np.clip(u_demo, 0, umax)

        # Environmental noise in rho
        if run_env:
            local_rho_3d = np.maximum(rho + sigma_env * env_noise_3d, 0.0)
            u_env += dt * (D * laplacian_3d_dirichlet(u_env, dx) + local_rho_3d * u_env * (1 - u_env / umax))
            u_env = np.clip(u_env, 0, umax)

        if abs(current_day - round(current_day)) < 1e-5:
            day_int = int(round(current_day))
            if day_int in save_days:
                if run_det:
                    results["det"][day_int] = u_det.copy()
                if run_demo:
                    results["demo"][day_int] = u_demo.copy()
                if run_env:
                    results["env"][day_int] = u_env.copy()

    return results, env_noise_3d


def simulate_3d_env(
    xx,
    yy,
    zz,
    save_days,
    steps,
    dt,
    dx,
    D,
    rho,
    umax,
    sigma_env,
    r_GTV,
    seed=17,
    corr_len_mm=6.0,
    env_seed_offset=2,
    as_dict=False,
):
    """Run only the 3D environmental-noise branch (same equation as simulate_3d_all)."""
    results, env_noise_3d = simulate_3d_all(
        xx,
        yy,
        zz,
        save_days,
        steps,
        dt,
        dx,
        D,
        rho,
        umax,
        sigma_demo=0.0,
        sigma_env=sigma_env,
        r_GTV=r_GTV,
        seed=seed,
        corr_len_mm=corr_len_mm,
        run_det=False,
        run_demo=False,
        run_env=True,
        env_seed_offset=env_seed_offset,
    )

    if as_dict:
        return {
            "results": results,
            "env": results.get("env", {}),
            "env_noise_3d": env_noise_3d,
        }

    return results, env_noise_3d

def extract_A_and_P(u_matrix, dx, dy, threshold=0.5):
    """
    Binarizes the tumor and extracts Perimeter and Area in 2D 
    strictly following pyradiomics/IBSI standards (Mesh Surface).
    """
    binary_tumor = (u_matrix > threshold).astype(int)
    
    # Extract the mesh contours
    contours = measure.find_contours(binary_tumor, threshold)
    
    Perimeter = 0.0
    Area = 0.0
    
    if contours:
        main_contour = max(contours, key=len)
        
        # --- 1. PERIMETER (Euclidean distance of mesh segments) ---
        diffs = np.diff(main_contour, axis=0)
        segment_lengths = np.sqrt((diffs[:, 0] * dx)**2 + (diffs[:, 1] * dy)**2)
        Perimeter = np.sum(segment_lengths)
        
        # --- 2. AREA (Mesh Surface via Shoelace formula) ---
        # measure.find_contours returns coordinates in (row, col) format, which is (y, x)
        y = main_contour[:, 0] * dy
        x = main_contour[:, 1] * dx
        
        # Shoelace formula: 0.5 * |sum(x_i * y_{i+1} - x_{i+1} * y_i)|
        # Using numpy dot product and np.roll (which shifts elements by 1) is extremely fast
        Area = 0.5 * np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
        
    # We return Perimeter first, Area second, to match your current A, V unpacking
    # (In your old code A = Perimeter, V = Area)
    return Perimeter, Area


def extract_S_and_V_3d(u_volume, dx, dy, dz, threshold=0.5):
    """
    Extract Surface Area (S) and Volume (V) from a 3D tumor mask using a mesh,
    following the same geometric idea used by PyRadiomics/IBSI:
    - Surface: sum of triangle areas on the ROI mesh.
    - Volume: sum of signed tetrahedron volumes formed by each mesh face and origin.
    """
    # If no meaningful tumor is present around the threshold, return zeros.
    if np.max(u_volume) <= threshold or np.count_nonzero(u_volume > threshold) < 4:
        return 0.0, 0.0

    # Zero-padding helps when the lesion touches the grid boundary.
    padded = np.pad(u_volume, pad_width=1, mode="constant", constant_values=0.0)

    try:
        verts, faces, _, _ = measure.marching_cubes(
            padded,
            level=threshold,
            spacing=(dx, dy, dz),
        )
    except ValueError:
        return 0.0, 0.0

    if faces.size == 0:
        return 0.0, 0.0

    # --- Surface area ---
    surface_area = float(measure.mesh_surface_area(verts, faces))

    # --- Mesh volume via tetrahedra with origin ---
    tri = verts[faces]  # (n_faces, 3, 3)
    v0 = tri[:, 0, :]
    v1 = tri[:, 1, :]
    v2 = tri[:, 2, :]
    signed_tetra = np.einsum("ij,ij->i", v0, np.cross(v1, v2)) / 6.0
    volume = float(np.abs(np.sum(signed_tetra)))

    return surface_area, volume

def simulate_2d_env(xx, yy, save_days, steps, dt, dx, dy, D, rho, umax, sigma_env, r_GTV, corr_len_mm, seed):
    """
    Simula SOLO el ruido ambiental y extrae las métricas A y V en los días indicados.
    Retorna una lista de diccionarios con los resultados.
    """
    u_env = init_2d_disk_from_coords(xx, yy, r_GTV, umax)
    
    env_noise_2d = make_env_noise_2d(u_env.shape[0], u_env.shape[1], dx, corr_len_mm=corr_len_mm, seed=seed)
    
    results_list = []
    
    for step in range(1, steps + 1):
        current_day = step * dt
        
        # Aquí pon EXACTAMENTE la ecuación de u_env que ya tienes en simulate_2d_all
        # Environmental noise in rho
        local_rho_2d = np.maximum(rho + sigma_env * env_noise_2d, 0.0)
        # (Uso una versión genérica como ejemplo, usa tu fórmula exacta de Fisher-KPP con ruido)
        
        u_env += dt * (D * laplacian_2d_dirichlet(u_env, dx) + local_rho_2d * u_env * (1 - u_env / umax))
        u_env = np.clip(u_env, 0, umax)
        
        # 4. Guardar Área y Perímetro solo en los save_days
        if np.isclose(current_day, save_days).any():
            A, V = extract_A_and_P(u_env, dx, dy, threshold=0.5)
            results_list.append({
                'day': current_day,
                'Perimeter_A': A,
                'Area_V': V
            })
            
    return results_list, u_env