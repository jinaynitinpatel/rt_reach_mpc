import numpy as np
import scipy.linalg
from scipy.spatial.transform import Rotation as SciPyRotation
import matplotlib.pyplot as plt
import matplotlib.lines
import matplotlib.ticker as ticker
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import cvxpy as cp
import time
import itertools
from scipy.spatial import ConvexHull
from pathlib import Path
from collections import OrderedDict # Added for unique legend entries

OUT_DIR = Path("figures")
OUT_DIR.mkdir(exist_ok=True)

# Zonotope Class
class Zonotope:
    def __init__(self, center, generators):
        self.c = np.asarray(center, dtype=float).reshape(-1, 1)
        self.G = np.asarray(generators, dtype=float)
        if self.G.ndim == 1 and self.G.size > 0:
            self.G = self.G.reshape(self.c.shape[0], -1)
        elif self.G.size == 0:
            self.G = np.zeros((self.c.shape[0], 0))
        if self.G.ndim != 2: raise ValueError("Generators must be 2D")
        if self.G.shape[0] != self.c.shape[0]: raise ValueError("Dim mismatch center/gen")

    @property
    def center(self): return self.c
    @property
    def generators(self): return self.G
    @property
    def dimension(self): return self.c.shape[0]
    @property
    def order(self): return 0 if self.G.size == 0 else self.G.shape[1]

    def __add__(self, other):
        if not isinstance(other, Zonotope):
            other = Zonotope(other, np.zeros((self.dimension, 0)))
        # Ensure consistent dimensions for addition if one set of generators is empty
        G1 = self.G
        G2 = other.G
        if G1.size == 0 and G2.size > 0:
            G1 = np.zeros((self.dimension, 0))
        elif G2.size == 0 and G1.size > 0:
            G2 = np.zeros((self.dimension, 0))
        
        return Zonotope(self.c + other.c, np.hstack([G1, G2]))

    def linear_transform(self, M):
        M = np.asarray(M)
        if M.ndim == 1: M = M.reshape(1, -1) # Ensure M is 2D
        new_c = M @ self.c
        new_G = M @ self.G if self.order > 0 else np.zeros((M.shape[0], 0))
        return Zonotope(new_c, new_G)

    def get_bounds(self):
        if self.order == 0: return self.c.flatten(), self.c.flatten()
        gsum = np.sum(np.abs(self.G), axis=1)
        return (self.c.flatten() - gsum, self.c.flatten() + gsum)

    def delete_zeros(self, tol=1e-9):
        if self.order == 0: return self
        keep = np.linalg.norm(self.G, axis=0) > tol
        return Zonotope(self.c, self.G[:, keep])

    def get_spatial_zonotope(self):
        # Ensure c and G are 2D arrays before slicing/stacking
        c_2d = self.c.reshape(-1, 1)
        G_2d = self.G.reshape(c_2d.shape[0], -1) if self.G.size > 0 else np.zeros((c_2d.shape[0],0))

        if self.dimension >= 3:
            return Zonotope(c_2d[:3], G_2d[:3, :]).delete_zeros()
        elif self.dimension == 2:
            return Zonotope(np.vstack([c_2d, [[0]]]),
                            np.vstack([G_2d, np.zeros((1, G_2d.shape[1]))]) if G_2d.size > 0 else np.zeros((3,0))
                           ).delete_zeros()
        elif self.dimension == 1:
            return Zonotope(np.vstack([c_2d, [[0]], [[0]]]),
                            np.vstack([G_2d, np.zeros((2, G_2d.shape[1]))]) if G_2d.size > 0 else np.zeros((3,0))
                           ).delete_zeros()
        else:
            raise ValueError("0-D zonotope not supported")
            
    def copy(self):
        return Zonotope(self.c.copy(), self.G.copy())

def select_generators_for_reduction(zono, num_generators_to_keep):
    c, G = zono.center, zono.generators
    if G.shape[1] == 0 or num_generators_to_keep >= G.shape[1]:
        return c, G, np.zeros_like(G[:, 0:0]) # Ensure Gr is (dim, 0)
    norms = np.sum(G ** 2, axis=0)
    idx = np.argsort(-norms) # Sort in descending order
    Gk = G[:, idx[:num_generators_to_keep]]
    Gr = G[:, idx[num_generators_to_keep:]]
    return c, Gk, Gr

def reduce_zonotope_underapprox_sum(zono, order_k):
    n_dim, G_orig = zono.c.shape[0], zono.G
    m_total_gens = G_orig.shape[1]
    if m_total_gens == 0: return zono # No generators to reduce
    N_keep = int(order_k) -1
    if N_keep < 0 : N_keep = 0
    if N_keep >= m_total_gens: return zono
    c, Gk, Gr = select_generators_for_reduction(zono, N_keep)
    if Gr.shape[1] == 0:
        return Zonotope(c, Gk).delete_zeros()
    g_sum = np.sum(Gr, axis=1, keepdims=True)
    return Zonotope(c, np.hstack((Gk, g_sum))).delete_zeros()


def any_zonotope_intersects_obstacles(zono_to_check, list_of_obstacles, relevant_dims=slice(0, 3)):
    if zono_to_check.dimension < np.max(np.arange(zono_to_check.dimension)[relevant_dims]) +1 and zono_to_check.dimension <3 :
        zono_spatial_check = zono_to_check.get_spatial_zonotope()
    else:
        zono_spatial_check = zono_to_check
    mn_zono, mx_zono = zono_spatial_check.get_bounds()
    max_relevant_dim_idx = 0
    if isinstance(relevant_dims, slice):
        max_relevant_dim_idx = relevant_dims.stop -1 if relevant_dims.stop is not None else zono_spatial_check.dimension -1
    elif isinstance(relevant_dims, (list, np.ndarray)):
        max_relevant_dim_idx = np.max(relevant_dims)
    if mn_zono.shape[0] <= max_relevant_dim_idx :
        return False
    mn_rel, mx_rel = mn_zono[relevant_dims], mx_zono[relevant_dims]
    for obs in list_of_obstacles:
        mn_o, mx_o = obs.get_bounds()
        mn_o_rel, mx_o_rel = mn_o[relevant_dims], mx_o[relevant_dims]
        if np.all(mn_rel <= mx_o_rel) and np.all(mx_rel >= mn_o_rel):
            return True
    return False

def shrink_zonotope_to_avoid_obstacles(zono, obstacles, relevant_dims_slice=slice(0, 3), num_reduction_attempts=5, min_k_factor=0.1, method="sum"):
    if not any_zonotope_intersects_obstacles(zono, obstacles, relevant_dims_slice):
        return zono, True
    if zono.order <=1:
        return zono, False
    k_target_orders = np.linspace(1, zono.order, num_reduction_attempts, dtype=int)[::-1]
    k_target_orders = np.unique(k_target_orders)[::-1]
    if k_target_orders.size == 0 or k_target_orders[0] < 1 : k_target_orders = np.array([1])
    last_shrunk_zono = zono
    for k_val_target_order in k_target_orders:
        if k_val_target_order >= zono.order:
            reduced_zono = zono
        else:
            if method == "sum":
                reduced_zono = reduce_zonotope_underapprox_sum(zono, k_val_target_order)
            else:
                reduced_zono = zono
        last_shrunk_zono = reduced_zono
        if not any_zonotope_intersects_obstacles(reduced_zono, obstacles, relevant_dims_slice):
            return reduced_zono, True
    return last_shrunk_zono, False


def plot_zonotope_hull_3d(ax, zono, facecolor='blue', edgecolor='k', alpha=0.5, label_str=None):
    zono_spatial = zono.get_spatial_zonotope()
    c_3d = zono_spatial.center
    G_3d = zono_spatial.generators
    num_gens = G_3d.shape[1]
    if c_3d.shape[0] != 3: return None
    if num_gens == 0:
        return ax.scatter([c_3d[0,0]], [c_3d[1,0]], [c_3d[2,0]], color=facecolor, s=20,
                          label=label_str if label_str else "Zono (Point)", depthshade=False)
    plot_aabb_flag = False
    if num_gens > 12:
        plot_aabb_flag = True
    if not plot_aabb_flag:
        alpha_coeffs_tuples = list(itertools.product([-1, 1], repeat=num_gens))
        alpha_coeffs_matrix = np.array(alpha_coeffs_tuples).T
        vertices = (c_3d + G_3d @ alpha_coeffs_matrix).T
        if vertices.shape[0] < 4:
            plot_aabb_flag = True
    if plot_aabb_flag:
        min_b, max_b = zono_spatial.get_bounds()
        verts_aabb = [
            (min_b[0], min_b[1], min_b[2]), (max_b[0], min_b[1], min_b[2]),
            (max_b[0], max_b[1], min_b[2]), (min_b[0], max_b[1], min_b[2]),
            (min_b[0], min_b[1], max_b[2]), (max_b[0], min_b[1], max_b[2]),
            (max_b[0], max_b[1], max_b[2]), (min_b[0], max_b[1], max_b[2])
        ]
        faces_aabb = [
            [verts_aabb[0], verts_aabb[1], verts_aabb[2], verts_aabb[3]],
            [verts_aabb[4], verts_aabb[5], verts_aabb[6], verts_aabb[7]],
            [verts_aabb[0], verts_aabb[1], verts_aabb[5], verts_aabb[4]],
            [verts_aabb[1], verts_aabb[2], verts_aabb[6], verts_aabb[5]],
            [verts_aabb[2], verts_aabb[3], verts_aabb[7], verts_aabb[6]],
            [verts_aabb[3], verts_aabb[0], verts_aabb[4], verts_aabb[7]]
        ]
        poly_coll = Poly3DCollection(faces_aabb, facecolors=facecolor, linewidths=0.1,
                                     edgecolors=edgecolor, alpha=alpha,
                                     label=label_str if label_str else "Zono (AABB)")
        ax.add_collection3d(poly_coll)
        return poly_coll
    try:
        hull = ConvexHull(vertices, qhull_options='QJ')
        faces_hull = [vertices[simplex] for simplex in hull.simplices]
        poly_coll = Poly3DCollection(faces_hull, facecolors=facecolor, linewidths=0.5,
                                     edgecolors=edgecolor, alpha=alpha, label=label_str)
        ax.add_collection3d(poly_coll)
        return poly_coll
    except Exception as e:
        min_b, max_b = zono_spatial.get_bounds()
        verts_aabb_fallback = [
            (min_b[0], min_b[1], min_b[2]), (max_b[0], min_b[1], min_b[2]),
            (max_b[0], max_b[1], min_b[2]), (min_b[0], max_b[1], min_b[2]),
            (min_b[0], min_b[1], max_b[2]), (max_b[0], min_b[1], max_b[2]),
            (max_b[0], max_b[1], max_b[2]), (min_b[0], max_b[1], max_b[2])
        ]
        faces_aabb_fallback = [
            [verts_aabb_fallback[0], verts_aabb_fallback[1], verts_aabb_fallback[2], verts_aabb_fallback[3]],
            [verts_aabb_fallback[4], verts_aabb_fallback[5], verts_aabb_fallback[6], verts_aabb_fallback[7]],
            [verts_aabb_fallback[0], verts_aabb_fallback[1], verts_aabb_fallback[5], verts_aabb_fallback[4]],
            [verts_aabb_fallback[1], verts_aabb_fallback[2], verts_aabb_fallback[6], verts_aabb_fallback[5]],
            [verts_aabb_fallback[2], verts_aabb_fallback[3], verts_aabb_fallback[7], verts_aabb_fallback[6]],
            [verts_aabb_fallback[3], verts_aabb_fallback[0], verts_aabb_fallback[4], verts_aabb_fallback[7]]
        ]
        poly_coll = Poly3DCollection(faces_aabb_fallback, facecolors=facecolor, linewidths=0.1,
                                     edgecolors=edgecolor, alpha=alpha,
                                     label=label_str if label_str else "Zono (AABB Fallback)")
        ax.add_collection3d(poly_coll)
        return poly_coll


# Physical constants and setup
g = 9.8066; m_drone = 0.033; l = 0.0325
J = np.diag([1.395e-5, 1.395e-5, 2.173e-5])
C_d = 7.9379e-6; C_t = 3.25e-4
u_hover = np.sqrt(m_drone * g / (4 * C_t))

obstacles_aabb = [
    {'x': [0.3, 0.7], 'y': [0.1, 0.5], 'z': [0.7, 0.9]},
    {'x': [-0.5, -0.1], 'y': [-0.4, 0.0], 'z': [1.0, 1.2]},
    {'x': [-0.2, 0.2], 'y': [-0.8, -0.5], 'z': [0.5, 0.8]}
]
def aabb_to_zonotope(aabb):
    c = np.array([
        (aabb['x'][0] + aabb['x'][1]) / 2,
        (aabb['y'][0] + aabb['y'][1]) / 2,
        (aabb['z'][0] + aabb['z'][1]) / 2
    ]).reshape(-1, 1)
    G = np.diag([(aabb['x'][1] - aabb['x'][0]) / 2, (aabb['y'][1] - aabb['y'][0]) / 2, (aabb['z'][1] - aabb['z'][0]) / 2])
    return Zonotope(c, G)
obstacle_zonotopes = [aabb_to_zonotope(obs_aabb) for obs_aabb in obstacles_aabb]

Ts_mpc = 0.05; Ts_reach = 0.05; N_mpc = 5; N_reach = 15
du_lim = 1.0; du_min = -du_lim * np.ones(4); du_max = du_lim * np.ones(4)
Q = np.diag([20, 20, 20, 5, 5, 5, 5, 5, 5, 5, 5, 5])
R_cost = 0.001 * np.eye(4)
Qf = 10 * Q
slackPenalty = 1e5
goal_tol = 0.01
Tsteps_max = 500
x_init = np.array([0.0, 0.0, 0.0])
x_final = np.array([-0.25, -1, 1.2])
traj_duration_global = 12.0
Tsteps_global = int(traj_duration_global / Ts_mpc)
t_vec_sim = np.arange(Tsteps_global + 1) * Ts_mpc

def min_jerk_traj_derivatives(p0, pf, T, t_vec):
    p0 = np.asarray(p0); pf = np.asarray(pf)
    D = pf - p0
    tau = t_vec / T if T > 1e-6 else np.ones_like(t_vec)
    tau = np.clip(tau, 0, 1)
    s = 10 * tau ** 3 - 15 * tau ** 4 + 6 * tau ** 5
    pos = p0[:, None] + (D[:, None] * s)
    if T < 1e-6:
        vel = np.zeros_like(pos); acc = np.zeros_like(pos)
    else:
        s_dot = (30 * tau ** 2 - 60 * tau ** 3 + 30 * tau ** 4) / T
        vel = D[:, None] * s_dot
        s_ddot = (60 * tau - 180 * tau ** 2 + 120 * tau ** 3) / T ** 2
        acc = D[:, None] * s_ddot
    return pos, vel, acc

global_pos_ref, global_vel_ref, global_acc_ref = min_jerk_traj_derivatives(x_init, x_final, traj_duration_global, t_vec_sim)
x_ref_profile = global_pos_ref[0, :]
y_ref_profile = global_pos_ref[1, :]
z_ref_profile = global_pos_ref[2, :]
U_zono = Zonotope(np.zeros((4, 1)), np.diag([du_lim] * 4))

def eul2rotm_py(angles_rad): # ZYX convention
    return SciPyRotation.from_euler('ZYX', [angles_rad[2], angles_rad[1], angles_rad[0]], degrees=False).as_matrix()

def crazy_dynamics(x_state, u_cmd_vec, g_val, m_val, l_val, J_mtx, C_d_val, C_t_val):
    phi, theta, psi = x_state[3], x_state[4], x_state[5]
    vel_body = x_state[6:9]
    omega_body = x_state[9:12]
    R_bw = eul2rotm_py([phi, theta, psi])
    sin_phi, cos_phi = np.sin(phi), np.cos(phi)
    tan_theta = np.tan(theta)
    cos_theta_inv = 1e7 if abs(np.cos(theta)) < 1e-7 else 1.0 / np.cos(theta)
    T_ang_vel = np.array([[1, sin_phi * tan_theta, cos_phi * tan_theta],
                          [0, cos_phi,             -sin_phi],
                          [0, sin_phi * cos_theta_inv, cos_phi * cos_theta_inv]])
    u_sq = u_cmd_vec ** 2
    Mx = C_t_val * l_val / np.sqrt(2) * (-u_sq[0] - u_sq[1] + u_sq[2] + u_sq[3])
    My = C_t_val * l_val / np.sqrt(2) * (-u_sq[0] + u_sq[1] + u_sq[2] - u_sq[3])
    Mz = C_d_val * (-u_sq[0] + u_sq[1] - u_sq[2] + u_sq[3])
    Mb_body = np.array([Mx, My, Mz])
    F_total_thrust_body = C_t_val * np.sum(u_sq)
    Fb_body_thrust = np.array([0, 0, F_total_thrust_body])
    dx = np.zeros(12)
    dx[0:3] = R_bw @ vel_body
    dx[3:6] = T_ang_vel @ omega_body
    F_gravity_world = np.array([0, 0, -m_val * g_val])
    F_gravity_body = R_bw.T @ F_gravity_world
    Sum_Forces_body = Fb_body_thrust + F_gravity_body
    dx[6:9] = Sum_Forces_body / m_val - np.cross(omega_body, vel_body)
    dx[9:12] = np.linalg.solve(J_mtx, Mb_body - np.cross(omega_body, J_mtx @ omega_body))
    return dx

def linearise_crazy_py(f_dyn, x0_op, u0_op, g_v, m_v, l_v, J_m, C_d_v, C_t_v):
    eps_x, eps_u = 1e-7, 1e-7
    n_states, m_inputs = len(x0_op), len(u0_op)
    f0 = f_dyn(x0_op, u0_op, g_v, m_v, l_v, J_m, C_d_v, C_t_v)
    A_lin = np.zeros((n_states, n_states))
    B_lin = np.zeros((n_states, m_inputs))
    for i in range(n_states):
        x_pert = np.copy(x0_op); x_pert[i] += eps_x
        A_lin[:, i] = (f_dyn(x_pert, u0_op, g_v, m_v, l_v, J_m, C_d_v, C_t_v) - f0) / eps_x
    for j in range(m_inputs):
        u_pert = np.copy(u0_op); u_pert[j] += eps_u
        B_lin[:, j] = (f_dyn(x0_op, u_pert, g_v, m_v, l_v, J_m, C_d_v, C_t_v) - f0) / eps_u
    return A_lin, B_lin

def discretize_system(A_cont, B_cont, Ts_sample):
    n_states = A_cont.shape[0]
    m_inputs = B_cont.shape[1] if B_cont.ndim > 1 and B_cont.shape[1] > 0 else 0
    if m_inputs > 0:
        M_aug = np.block([[A_cont, B_cont], [np.zeros((m_inputs, n_states)), np.zeros((m_inputs, m_inputs))]]) * Ts_sample
        Md_aug_exp = scipy.linalg.expm(M_aug)
        Ad_discrete = Md_aug_exp[:n_states, :n_states]
        Bd_discrete = Md_aug_exp[:n_states, n_states:]
    else:
        Ad_discrete = scipy.linalg.expm(A_cont * Ts_sample)
        Bd_discrete = np.zeros((n_states, 0))
    return Ad_discrete, Bd_discrete

# --- Live Plot Setup ---
plt.ion()
fig_3d_live = plt.figure(figsize=(12, 9))
ax_3d_live = fig_3d_live.add_subplot(111, projection='3d')
ax_3d_live.set_xlabel('X (m)'); ax_3d_live.set_ylabel('Y (m)'); ax_3d_live.set_zlabel('Z (m)')
ax_3d_live.set_title('Crazyflie MPC (Live)')
ax_3d_live.grid(True)
obs_colors_list_live = ['gray', 'darkred', 'salmon'] # For obstacles
# Define consistent trajectory colors (can be used across plots)
color_actual_trajectory = '#2ca02c' # Greenish (used in Fig 3, Fig 4)
color_reference_trajectory = '#d62728' # Reddish (used in Fig 3, Fig 4)
color_live_trajectory = 'b' # Blue for live updates, distinct from final plots

for i, obs_zono_live in enumerate(obstacle_zonotopes):
    plot_zonotope_hull_3d(ax_3d_live, obs_zono_live, facecolor=obs_colors_list_live[i % len(obs_colors_list_live)],
                          edgecolor='black', alpha=0.4, label_str=f'Obstacle {i+1}')
traj_line_plot_live, = ax_3d_live.plot([], [], [], color=color_live_trajectory, linestyle='-', linewidth=2, label='Drone Trajectory (Live)')
ref_traj_3d_plot_live, = ax_3d_live.plot(x_ref_profile, y_ref_profile, z_ref_profile,
                                          color='k', linestyle='--', # Black dashed for live global guideline
                                          linewidth=1.5, alpha=0.7, label='Global Guideline')
tube_segment_patches_list_live = [None] * N_reach

# --- Simulation Initialization ---
x_current_state = np.zeros(12)
x_current_state[0:3] = x_init
x_history_log = [x_current_state.copy()]
u_history_log = []
step = 0
reached_goal = False
iteration_times = []
total_simulation_time_start = time.time()
snapshot_plot_times = [5, 16.0]
detailed_snapshots_for_plotting = []
print("Starting simulation...")

# --- Main Simulation Loop ---
while step < Tsteps_max:
    iter_start_time = time.time()
    current_sim_time = step * Ts_mpc
    pos_err = np.linalg.norm(x_current_state[0:3] - x_final)
    if pos_err < goal_tol:
        print(f"Goal reached in {step} steps! Total time: {current_sim_time:.2f}s")
        reached_goal = True
        break
    A_cont_r, B_cont_r_du = linearise_crazy_py(crazy_dynamics, x_current_state, u_hover * np.ones(4),
                                               g, m_drone, l, J, C_d, C_t)
    Ad_r, Bd_r_du = discretize_system(A_cont_r, B_cont_r_du, Ts_reach)
    d_reach_offset_cont_val = crazy_dynamics(x_current_state, u_hover * np.ones(4), g, m_drone, l, J, C_d, C_t) \
                              - (A_cont_r @ x_current_state)
    d_reach_offset_disc_val = (Ts_reach * d_reach_offset_cont_val).reshape(-1, 1)
    offset_zono_r_step = Zonotope(d_reach_offset_disc_val, np.zeros((x_current_state.shape[0], 0)))
    current_zono_for_tube = Zonotope(x_current_state.reshape(-1, 1), np.zeros((x_current_state.shape[0], 0)))
    xmin_tube_mpc_bounds = np.zeros((3, N_reach))
    xmax_tube_mpc_bounds = np.zeros((3, N_reach))
    unresolvable_collision_flag = False
    frs_sets_this_iteration_for_snapshot = []
    for k_r_step in range(N_reach):
        term_Ad_Zk = current_zono_for_tube.linear_transform(Ad_r)
        term_Bd_U = U_zono.linear_transform(Bd_r_du)
        raw_propagated_zono = term_Ad_Zk + term_Bd_U + offset_zono_r_step
        raw_propagated_zono = raw_propagated_zono.delete_zeros()
        if raw_propagated_zono.order > 2 * raw_propagated_zono.dimension + 10:
            raw_propagated_zono = reduce_zonotope_underapprox_sum(raw_propagated_zono,
                                                                  int(1.5 * raw_propagated_zono.dimension) + 5)
        initial_coll = any_zonotope_intersects_obstacles(raw_propagated_zono, obstacle_zonotopes)
        zono_for_mpc_constraints = raw_propagated_zono.copy()
        zono_for_viz = raw_propagated_zono.copy()
        is_viz_safe = not initial_coll
        if initial_coll:
            shrunk_zono, made_safe = shrink_zonotope_to_avoid_obstacles(
                raw_propagated_zono, obstacle_zonotopes, method="sum",
                num_reduction_attempts=5, min_k_factor=0.05
            )
            zono_for_viz = shrunk_zono.copy()
            is_viz_safe = made_safe
            if made_safe:
                zono_for_mpc_constraints = shrunk_zono.copy()
            else:
                unresolvable_collision_flag = True
                zono_for_mpc_constraints = shrunk_zono.copy()
                if k_r_step == 0:
                    print(f"  Timestep {step}: WARNING - Unresolvable FRS collision at FRS segment {k_r_step+1}")
        min_b_mpc, max_b_mpc = zono_for_mpc_constraints.get_bounds()
        if min_b_mpc.shape[0] >=3:
            xmin_tube_mpc_bounds[:, k_r_step] = min_b_mpc[:3]
            xmax_tube_mpc_bounds[:, k_r_step] = max_b_mpc[:3]
        else:
            xmin_tube_mpc_bounds[:, k_r_step] = -np.inf
            xmax_tube_mpc_bounds[:, k_r_step] = np.inf
        frs_sets_this_iteration_for_snapshot.append(zono_for_viz.copy())
        if tube_segment_patches_list_live[k_r_step] is not None:
            tube_segment_patches_list_live[k_r_step].remove()
            tube_segment_patches_list_live[k_r_step] = None
        fcolor = 'deepskyblue' if is_viz_safe else 'orangered'
        alpha_val_FRS = 0.1 if is_viz_safe else 0.15
        tube_segment_patches_list_live[k_r_step] = plot_zonotope_hull_3d(ax_3d_live, zono_for_viz,
            facecolor=fcolor, edgecolor='lightsteelblue', alpha=alpha_val_FRS)
        current_zono_for_tube = raw_propagated_zono.copy()
    for target_plot_time_check in snapshot_plot_times:
        if abs(current_sim_time - target_plot_time_check) < (Ts_mpc / 2.0):
            already_stored_flag = any(
                abs(snap['time_actual'] - current_sim_time) < (Ts_mpc / 2.0)
                for snap in detailed_snapshots_for_plotting
            )
            if not already_stored_flag:
                print(f"Storing detailed snapshot data for t_actual = {current_sim_time:.2f}s (target: {target_plot_time_check}s)")
                detailed_snapshots_for_plotting.append({
                    'time_actual': current_sim_time,
                    'time_target': target_plot_time_check,
                    'trajectory_history': [s.copy() for s in x_history_log],
                    'frs_at_iteration': [z.copy() for z in frs_sets_this_iteration_for_snapshot],
                    'current_drone_state': x_current_state.copy(),
                    'obstacles': [o.copy() for o in obstacle_zonotopes]
                })
            break
    idx_last_ref = min(step + N_mpc, Tsteps_global)
    p0_ref_mpc = x_current_state[:3]
    pf_ref_mpc = global_pos_ref[:, idx_last_ref]
    T_remain_mpc = N_mpc * Ts_mpc
    t_ref_horizon_mpc = np.arange(N_mpc+1) * Ts_mpc
    traj_seg_mpc, _, _ = min_jerk_traj_derivatives(p0_ref_mpc, pf_ref_mpc, T_remain_mpc, t_ref_horizon_mpc)
    xref_target_mpc = np.zeros((12, N_mpc + 1))
    xref_target_mpc[:3, :] = traj_seg_mpc
    for k_mpc_yaw in range(N_mpc+1):
        if k_mpc_yaw < N_mpc :
            dx_yaw = traj_seg_mpc[0, k_mpc_yaw+1] - traj_seg_mpc[0, k_mpc_yaw]
            dy_yaw = traj_seg_mpc[1, k_mpc_yaw+1] - traj_seg_mpc[1, k_mpc_yaw]
        else:
            dx_yaw = traj_seg_mpc[0, k_mpc_yaw] - traj_seg_mpc[0, k_mpc_yaw-1] if k_mpc_yaw > 0 else 0
            dy_yaw = traj_seg_mpc[1, k_mpc_yaw] - traj_seg_mpc[1, k_mpc_yaw-1] if k_mpc_yaw > 0 else 0
        psi_ref = x_current_state[5] if abs(dx_yaw) + abs(dy_yaw) < 1e-3 else np.arctan2(dy_yaw, dx_yaw)
        xref_target_mpc[5, k_mpc_yaw] = psi_ref
    if unresolvable_collision_flag:
        print(f"  Timestep {step}: Unresolvable FRS collision. MPC ref modified to hover/climb slightly.")
        for k_mpc_ref_mod in range(N_mpc+1):
            xref_target_mpc[0:2, k_mpc_ref_mod] = x_current_state[0:2]
            xref_target_mpc[2, k_mpc_ref_mod] = x_current_state[2] + 0.005 * k_mpc_ref_mod
            xref_target_mpc[3:5, k_mpc_ref_mod] = 0
            xref_target_mpc[5, k_mpc_ref_mod] = x_current_state[5]
            xref_target_mpc[6:, k_mpc_ref_mod] = 0
    A_c_mpc, B_c_mpc_du = linearise_crazy_py(crazy_dynamics, x_current_state, u_hover * np.ones(4),
                                           g, m_drone, l, J, C_d, C_t)
    Ad_mpc_d, Bd_mpc_d_du = discretize_system(A_c_mpc, B_c_mpc_du, Ts_mpc)
    d_mpc_offset_c = crazy_dynamics(x_current_state, u_hover * np.ones(4), g, m_drone, l, J, C_d, C_t) \
                     - (A_c_mpc @ x_current_state)
    d_mpc_offset_d_val = Ts_mpc * d_mpc_offset_c
    xs_cvx_var = cp.Variable((12, N_mpc + 1))
    du_cvx_var = cp.Variable((4, N_mpc))
    sl_cvx_var_pos = cp.Variable((3, N_mpc), nonneg=True)
    constraints_list_mpc = [xs_cvx_var[:, 0] == x_current_state]
    cost_val_mpc = 0.0
    for k_mpc_loop in range(N_mpc):
        constraints_list_mpc.append(
            xs_cvx_var[:, k_mpc_loop+1] == Ad_mpc_d @ xs_cvx_var[:, k_mpc_loop] +
                                          Bd_mpc_d_du @ du_cvx_var[:, k_mpc_loop] +
                                          d_mpc_offset_d_val
        )
        constraints_list_mpc.extend([du_min <= du_cvx_var[:, k_mpc_loop], du_cvx_var[:, k_mpc_loop] <= du_max])
        r_tube_idx = min(k_mpc_loop, N_reach - 1)
        slack_k = sl_cvx_var_pos[:, k_mpc_loop]
        constraints_list_mpc.extend([
            xs_cvx_var[:3, k_mpc_loop+1] >= xmin_tube_mpc_bounds[:, r_tube_idx] - slack_k,
            xs_cvx_var[:3, k_mpc_loop+1] <= xmax_tube_mpc_bounds[:, r_tube_idx] + slack_k
        ])
        cost_val_mpc += cp.quad_form(xs_cvx_var[:, k_mpc_loop] - xref_target_mpc[:, k_mpc_loop], Q)
        cost_val_mpc += cp.quad_form(du_cvx_var[:, k_mpc_loop], R_cost)
        cost_val_mpc += slackPenalty * cp.sum(slack_k)
    cost_val_mpc += cp.quad_form(xs_cvx_var[:, N_mpc] - xref_target_mpc[:, N_mpc], Qf)
    problem_obj_mpc = cp.Problem(cp.Minimize(cost_val_mpc), constraints_list_mpc)
    du_optimal_first = np.zeros(4)
    try:
        problem_obj_mpc.solve(solver=cp.OSQP, verbose=False, warm_start=True,
                              eps_abs=1e-4, eps_rel=1e-4, max_iter=25000)
    except cp.SolverError:
        print(f"  Timestep {step}: CVXPY SolverError. Using fallback (last valid or zero du).")
        if step > 0 and len(u_history_log) > 0 and u_history_log[-1] is not None:
            du_optimal_first = np.clip(u_history_log[-1] - (u_hover * np.ones(4)), du_min, du_max)
    if problem_obj_mpc.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
        if du_cvx_var.value is not None:
            du_optimal_first = du_cvx_var[:, 0].value
        elif step > 0 and len(u_history_log) > 0 and u_history_log[-1] is not None:
            du_optimal_first = np.clip(u_history_log[-1] - (u_hover * np.ones(4)), du_min, du_max)
            if problem_obj_mpc.status == cp.OPTIMAL_INACCURATE:
                print(f"  Timestep {step}: MPC OPTIMAL_INACCURATE, du_cvx_var.value is None. Using fallback.")
    else:
        print(f"  Timestep {step}: MPC optimization status: {problem_obj_mpc.status}. Using fallback.")
        if step > 0 and len(u_history_log) > 0 and u_history_log[-1] is not None and np.all(np.isfinite(u_history_log[-1])):
            du_optimal_first = np.clip(u_history_log[-1] - (u_hover * np.ones(4)), du_min, du_max)
    u_cmd_current_val = u_hover * np.ones(4) + du_optimal_first
    u_min_abs = u_hover + du_min[0]
    u_max_abs = u_hover + du_max[0]
    u_cmd_current_val = np.clip(u_cmd_current_val, u_min_abs, u_max_abs)
    x_dot_val = crazy_dynamics(x_current_state, u_cmd_current_val, g, m_drone, l, J, C_d, C_t)
    x_current_state = x_current_state + Ts_mpc * x_dot_val
    x_history_log.append(x_current_state.copy())
    u_history_log.append(u_cmd_current_val.copy())
    xs_arr_live_update = np.array(x_history_log).T
    traj_line_plot_live.set_data(xs_arr_live_update[0, :step+2], xs_arr_live_update[1, :step+2])
    traj_line_plot_live.set_3d_properties(xs_arr_live_update[2, :step+2])
    current_x_min, current_x_max = np.min(xs_arr_live_update[0, :step+2]), np.max(xs_arr_live_update[0, :step+2])
    current_y_min, current_y_max = np.min(xs_arr_live_update[1, :step+2]), np.max(xs_arr_live_update[1, :step+2])
    current_z_min, current_z_max = np.min(xs_arr_live_update[2, :step+2]), np.max(xs_arr_live_update[2, :step+2])
    ax_3d_live.set_xlim(min(current_x_min, x_init[0], x_final[0]) - 0.5, max(current_x_max, x_init[0], x_final[0]) + 0.5)
    ax_3d_live.set_ylim(min(current_y_min, x_init[1], x_final[1]) - 0.5, max(current_y_max, x_init[1], x_final[1]) + 0.5)
    ax_3d_live.set_zlim(min(0, current_z_min, x_init[2], x_final[2]) - 0.2, max(current_z_max, x_init[2], x_final[2]) + 0.5)
    plt.gcf().canvas.flush_events()
    plt.pause(0.0001)
    iter_end_time = time.time()
    iteration_times.append(iter_end_time - iter_start_time)
    if step % 20 == 0:
        print(f"Sim Step: {step+1}, Time: {current_sim_time+Ts_mpc:.2f}s, Pos Err: {pos_err:.3f}m, Iter Time: {iteration_times[-1]*1000:.1f}ms")
    step += 1

total_simulation_time_end = time.time()
print(f"Simulation finished in {total_simulation_time_end - total_simulation_time_start:.2f} seconds.")
if reached_goal:
    print(f"Reached goal at step {step}, simulation time {step*Ts_mpc:.2f}s.")
else:
    print(f"Goal not reached. Stopped at step {step}, simulation time {step*Ts_mpc:.2f}s.")
if iteration_times:
    avg_iter_time = np.mean(iteration_times)
    print(f"Average iteration time: {avg_iter_time*1000:.2f} ms")
plt.ioff()

x_history_log_arr = np.array(x_history_log).T
u_history_log_arr = np.array(u_history_log).T if len(u_history_log) > 0 else np.empty((4, 0))
time_plot_vec_res = np.arange(x_history_log_arr.shape[1]) * Ts_mpc
max_sim_time_val = time_plot_vec_res[-1] if time_plot_vec_res.size > 0 else 0
max_ref_time_val = t_vec_sim[-1] if t_vec_sim.size > 0 else 0
if max_sim_time_val > max_ref_time_val and t_vec_sim.size > 0 and global_pos_ref.shape[1] > 0 :
    t_vec_sim_extended_plot = time_plot_vec_res
    x_ref_profile_extended_plot = np.full_like(t_vec_sim_extended_plot, global_pos_ref[0, -1])
    x_ref_profile_extended_plot[:len(global_pos_ref[0,:])] = global_pos_ref[0,:]
    y_ref_profile_extended_plot = np.full_like(t_vec_sim_extended_plot, global_pos_ref[1, -1])
    y_ref_profile_extended_plot[:len(global_pos_ref[1,:])] = global_pos_ref[1,:]
    z_ref_profile_extended_plot = np.full_like(t_vec_sim_extended_plot, global_pos_ref[2, -1])
    z_ref_profile_extended_plot[:len(global_pos_ref[2,:])] = global_pos_ref[2,:]
    if global_vel_ref.shape[1] > 0:
        vx_ref_extended_plot = np.full_like(t_vec_sim_extended_plot, global_vel_ref[0, -1])
        vx_ref_extended_plot[:len(global_vel_ref[0,:])] = global_vel_ref[0,:]
        vy_ref_extended_plot = np.full_like(t_vec_sim_extended_plot, global_vel_ref[1, -1])
        vy_ref_extended_plot[:len(global_vel_ref[1,:])] = global_vel_ref[1,:]
        vz_ref_extended_plot = np.full_like(t_vec_sim_extended_plot, global_vel_ref[2, -1])
        vz_ref_extended_plot[:len(global_vel_ref[2,:])] = global_vel_ref[2,:]
    else:
        vx_ref_extended_plot = np.zeros_like(t_vec_sim_extended_plot)
        vy_ref_extended_plot = np.zeros_like(t_vec_sim_extended_plot)
        vz_ref_extended_plot = np.zeros_like(t_vec_sim_extended_plot)
else:
    t_vec_sim_extended_plot = t_vec_sim
    x_ref_profile_extended_plot = x_ref_profile
    y_ref_profile_extended_plot = y_ref_profile
    z_ref_profile_extended_plot = z_ref_profile
    if global_vel_ref.shape[1] > 0:
        vx_ref_extended_plot = global_vel_ref[0,:]
        vy_ref_extended_plot = global_vel_ref[1,:]
        vz_ref_extended_plot = global_vel_ref[2,:]
    else:
        vx_ref_extended_plot = np.zeros_like(t_vec_sim_extended_plot) if t_vec_sim_extended_plot.size > 0 else np.array([])
        vy_ref_extended_plot = np.zeros_like(t_vec_sim_extended_plot) if t_vec_sim_extended_plot.size > 0 else np.array([])
        vz_ref_extended_plot = np.zeros_like(t_vec_sim_extended_plot) if t_vec_sim_extended_plot.size > 0 else np.array([])
plt.rcParams.update({'font.size': 12, 'lines.linewidth': 2, 'axes.grid': True,
                     'grid.linestyle': ':', 'axes.labelweight': 'bold'})

# Figure 1: State vs Time
fig_states, (ax_pos, ax_ang) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
fig_states.subplots_adjust(hspace=0.15)
ax_pos.plot(time_plot_vec_res, x_history_log_arr[0], label='X Actual', color='#1f77b4')
ax_pos.plot(t_vec_sim_extended_plot, x_ref_profile_extended_plot, '--', color='#ff7f0e', label='X Reference')
ax_pos.plot(time_plot_vec_res, x_history_log_arr[1], label='Y Actual', color=color_actual_trajectory) # Using defined color
ax_pos.plot(t_vec_sim_extended_plot, y_ref_profile_extended_plot, '--', color=color_reference_trajectory, label='Y Reference') # Using defined color
ax_pos.plot(time_plot_vec_res, x_history_log_arr[2], label='Z Actual', color='#9467bd')
ax_pos.plot(t_vec_sim_extended_plot, z_ref_profile_extended_plot, '--', color='#8c564b', label='Z Reference')
ax_pos.set_ylabel('Position [m]')
ax_pos.legend(ncol=3, loc='upper right', bbox_to_anchor=(1, 0.80), framealpha=0.9)
ax_ang.plot(time_plot_vec_res, np.rad2deg(x_history_log_arr[3]), label='Roll (φ)', color='#e377c2')
ax_ang.plot(time_plot_vec_res, np.rad2deg(x_history_log_arr[4]), label='Pitch (θ)', color='#7f7f7f')
ax_ang.plot(time_plot_vec_res, np.rad2deg(x_history_log_arr[5]), label='Yaw (ψ)', color='#bcbd22')
ax_ang.set_ylabel('Euler Angles [deg]')
ax_ang.set_xlabel('Time [s]')
ax_ang.legend(loc='best')
fig_states.savefig(OUT_DIR/'states_vs_time.pdf', bbox_inches='tight')
fig_states.savefig(OUT_DIR/'states_vs_time.png', bbox_inches='tight', dpi=300)

# Figure 2: Control Inputs vs Time
fig_controls = plt.figure(figsize=(10, 5))
ax_controls = fig_controls.add_subplot(111)
if u_history_log_arr.size > 0:
    colors_ctrl = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    labels_ctrl = [f'Motor {i+1}' for i in range(4)]
    time_u_plot = np.arange(u_history_log_arr.shape[1]) * Ts_mpc
    for i in range(4):
        ax_controls.step(time_u_plot, u_history_log_arr[i,:], where='post', color=colors_ctrl[i], label=labels_ctrl[i])
    ax_controls.axhline(u_hover, color='k', linestyle='--', label=f'Hover Thrust ({u_hover:.2f})')
    ax_controls.set_ylabel('Motor Command [√(Thrust)]')
    ax_controls.set_xlabel('Time [s]')
    ax_controls.legend(ncol=2, loc='upper right')
else:
    ax_controls.text(0.5, 0.5, 'No Control Data', ha='center', va='center', transform=ax_controls.transAxes)
fig_controls.savefig(OUT_DIR/'controls_vs_time.pdf', bbox_inches='tight')
fig_controls.savefig(OUT_DIR/'controls_vs_time.png', bbox_inches='tight', dpi=300)

# Figure 3: 3D Trajectory with Obstacles
fig_traj3d = plt.figure(figsize=(10, 8))
fig_traj3d.subplots_adjust(left=0.05, right=0.95, bottom=0.05, top=0.88)
ax_traj3d = fig_traj3d.add_subplot(111, projection='3d')
ax_traj3d.plot(x_history_log_arr[0,:], x_history_log_arr[1,:], x_history_log_arr[2,:], color=color_actual_trajectory, label='Actual Trajectory', zorder=1)
ax_traj3d.plot(x_ref_profile, y_ref_profile, z_ref_profile, '--', color=color_reference_trajectory, label='Reference Trajectory', zorder=1)
ax_traj3d.scatter(*x_init, s=150, c='lime', marker='o', edgecolor='k', label='Start Point', zorder=3, depthshade=False)
ax_traj3d.scatter(*x_final, s=250, c='red', marker='*', edgecolor='k', label='Target Point', zorder=3, depthshade=False)
legend_handles_auto_fig3, labels_auto_fig3 = ax_traj3d.get_legend_handles_labels()
obstacle_legend_handles_custom_fig3 = []
for i, obs_zono_plot_fig3 in enumerate(obstacle_zonotopes):
    obs_face_color_fig3 = obs_colors_list_live[i % len(obs_colors_list_live)]
    plot_zonotope_hull_3d(ax_traj3d, obs_zono_plot_fig3, facecolor=obs_face_color_fig3, edgecolor='k', alpha=0.3)
    obstacle_legend_handles_custom_fig3.append(plt.Rectangle((0,0),1,1,fc=obs_face_color_fig3, alpha=0.3, ec='k', label=f'Obstacle {i+1}'))
all_legend_handles_fig3 = legend_handles_auto_fig3 + obstacle_legend_handles_custom_fig3
all_labels_fig3 = labels_auto_fig3 + [h.get_label() for h in obstacle_legend_handles_custom_fig3]
all_x_coords_fig3 = np.concatenate((x_history_log_arr[0,:], x_ref_profile, [obs.center[0,0] for obs in obstacle_zonotopes]))
all_y_coords_fig3 = np.concatenate((x_history_log_arr[1,:], y_ref_profile, [obs.center[1,0] for obs in obstacle_zonotopes]))
all_z_coords_fig3 = np.concatenate((x_history_log_arr[2,:], z_ref_profile, [obs.center[2,0] for obs in obstacle_zonotopes]))
max_n_ticks_fig3 = 4
ax_traj3d.xaxis.set_major_locator(ticker.MaxNLocator(max_n_ticks_fig3))
ax_traj3d.yaxis.set_major_locator(ticker.MaxNLocator(max_n_ticks_fig3))
ax_traj3d.zaxis.set_major_locator(ticker.MaxNLocator(max_n_ticks_fig3))
ax_traj3d.set(xlabel='X [m]', ylabel='Y [m]', zlabel='Z [m]',
              xlim3d=(np.min(all_x_coords_fig3)-0.5, np.max(all_x_coords_fig3)+0.5),
              ylim3d=(np.min(all_y_coords_fig3)-0.5, np.max(all_y_coords_fig3)+0.5),
              zlim3d=(min(0, np.min(all_z_coords_fig3))-0.2, np.max(all_z_coords_fig3)+0.5))
ax_traj3d.view_init(elev=30, azim=0)
fig_traj3d.legend(handles=all_legend_handles_fig3, labels=all_labels_fig3, loc='upper center', ncol=3,
                  bbox_to_anchor=(0.5, 0.95), frameon=True, framealpha=0.9)
fig_traj3d.savefig(OUT_DIR/'3d_trajectory.pdf', bbox_inches='tight')
fig_traj3d.savefig(OUT_DIR/'3d_trajectory.png', bbox_inches='tight', dpi=300)

# Figure 4: Simulation Snapshots (Original Style)
snapshot_times_ref_fig4 = [0.25*traj_duration_global, 0.5*traj_duration_global, 0.75*traj_duration_global, traj_duration_global]
snapshot_steps_actual_fig4 = []
for t_snap_fig4 in snapshot_times_ref_fig4:
    if time_plot_vec_res.size > 0:
        idx_fig4 = np.searchsorted(time_plot_vec_res, t_snap_fig4)
        snapshot_steps_actual_fig4.append(min(idx_fig4, x_history_log_arr.shape[1] - 1))
    else: snapshot_steps_actual_fig4.append(0)
snapshot_steps_actual_fig4 = sorted(list(set(snapshot_steps_actual_fig4)))
if len(snapshot_steps_actual_fig4) > 4: snapshot_steps_actual_fig4 = snapshot_steps_actual_fig4[:4]
elif len(snapshot_steps_actual_fig4) == 0 and x_history_log_arr.shape[1] > 0: snapshot_steps_actual_fig4 = [x_history_log_arr.shape[1] // 2]

if x_history_log_arr.shape[1] > 0 and snapshot_steps_actual_fig4:
    fig_snapshots, axs_snap = plt.subplots(2, 2, subplot_kw={'projection': '3d'}, figsize=(12, 10))
    fig_snapshots.subplots_adjust(wspace=0.1, hspace=0.15, top=0.84)
    legend_elements_snap_fig4 = [
        matplotlib.lines.Line2D([0], [0], color=color_actual_trajectory, lw=2, label='Trajectory'),
        matplotlib.lines.Line2D([0], [0], linestyle='--', color=color_reference_trajectory, lw=1, label='Reference'),
        matplotlib.lines.Line2D([0], [0], marker='o', color='w', label='Start', mfc='lime', ms=8, mec='k'),
        matplotlib.lines.Line2D([0], [0], marker='*', color='w', label='Target', mfc='red', ms=12, mec='k'),
        matplotlib.lines.Line2D([0], [0], marker='D', color='w', label='Drone Pos.', mfc='black', ms=8, mec='w')]
    for obs_idx_leg_fig4 in range(min(len(obstacle_zonotopes), len(obs_colors_list_live))):
        legend_elements_snap_fig4.append(plt.Rectangle((0,0),1,1,fc=obs_colors_list_live[obs_idx_leg_fig4 % len(obs_colors_list_live)], alpha=0.3, ec='k', label=f'Obstacle {obs_idx_leg_fig4+1}'))
    axs_flat_fig4 = axs_snap.flat
    i_ax_defined_fig4 = False
    for i_ax_fig4, s_step_snap_fig4 in enumerate(snapshot_steps_actual_fig4):
        i_ax_defined_fig4 = True
        if i_ax_fig4 >= len(axs_flat_fig4): break
        ax_s_fig4 = axs_flat_fig4[i_ax_fig4]
        ax_s_fig4.plot(x_history_log_arr[0,:s_step_snap_fig4+1], x_history_log_arr[1,:s_step_snap_fig4+1], x_history_log_arr[2,:s_step_snap_fig4+1], color=color_actual_trajectory, zorder=1, lw=1.5)
        if s_step_snap_fig4 < len(t_vec_sim_extended_plot):
            ax_s_fig4.plot(x_ref_profile_extended_plot[:s_step_snap_fig4+1], y_ref_profile_extended_plot[:s_step_snap_fig4+1], z_ref_profile_extended_plot[:s_step_snap_fig4+1], '--', color=color_reference_trajectory, zorder=1, lw=1, alpha=0.7)
        ax_s_fig4.scatter(*x_init, s=100, c='lime', marker='o', edgecolor='k', zorder=3, depthshade=False)
        ax_s_fig4.scatter(*x_final, s=150, c='red', marker='*', edgecolor='k', zorder=3, depthshade=False)
        ax_s_fig4.scatter(*x_history_log_arr[:3, s_step_snap_fig4], color='black', s=80, marker='D', edgecolor='w', zorder=4, depthshade=False)
        for obs_idx_snap_fig4, obs_zono_snap_fig4 in enumerate(obstacle_zonotopes):
            plot_zonotope_hull_3d(ax_s_fig4, obs_zono_snap_fig4, facecolor=obs_colors_list_live[obs_idx_snap_fig4 % len(obs_colors_list_live)], edgecolor='k', alpha=0.3)
        ax_s_fig4.set_title(f't = {time_plot_vec_res[s_step_snap_fig4]:.2f}s', pad=5)
        ax_s_fig4.set(xlabel='X', ylabel='Y', zlabel='Z')
        max_n_ticks_s_fig4 = 4
        ax_s_fig4.xaxis.set_major_locator(ticker.MaxNLocator(max_n_ticks_s_fig4))
        ax_s_fig4.yaxis.set_major_locator(ticker.MaxNLocator(max_n_ticks_s_fig4))
        ax_s_fig4.zaxis.set_major_locator(ticker.MaxNLocator(max_n_ticks_s_fig4))
        ax_s_fig4.set_xlim3d(np.min(all_x_coords_fig3)-0.5, np.max(all_x_coords_fig3)+0.5)
        ax_s_fig4.set_ylim3d(np.min(all_y_coords_fig3)-0.5, np.max(all_y_coords_fig3)+0.5)
        ax_s_fig4.set_zlim3d(min(0, np.min(all_z_coords_fig3))-0.2, np.max(all_z_coords_fig3)+0.5)
        ax_s_fig4.view_init(elev=30, azim=0)

    if i_ax_defined_fig4:
        for j_ax_fig4 in range(i_ax_fig4 + 1, len(axs_flat_fig4)): axs_flat_fig4[j_ax_fig4].set_visible(False)
    fig_snapshots.legend(handles=legend_elements_snap_fig4, loc='upper center', ncol=3,
                         bbox_to_anchor=(0.5, 0.96), framealpha=0.9)
    fig_snapshots.savefig(OUT_DIR/'trajectory_snapshots.pdf', bbox_inches='tight')
    fig_snapshots.savefig(OUT_DIR/'trajectory_snapshots.png', bbox_inches='tight', dpi=300)
else: print("Not enough data for original style snapshot plotting.")

# Figure 5: Linear Velocities vs Time
fig_lin_vel, ax_lin_vel = plt.subplots(figsize=(10, 5))
world_velocities_plot = np.zeros((3, x_history_log_arr.shape[1]))
for k_vel_plot in range(x_history_log_arr.shape[1]):
    R_bw_k_plot = eul2rotm_py(x_history_log_arr[3:6, k_vel_plot])
    world_velocities_plot[:, k_vel_plot] = R_bw_k_plot @ x_history_log_arr[6:9, k_vel_plot]
ax_lin_vel.plot(time_plot_vec_res, world_velocities_plot[0,:], label='$v_x$ Actual (World)', color='#1f77b4')
ax_lin_vel.plot(time_plot_vec_res, world_velocities_plot[1,:], label='$v_y$ Actual (World)', color=color_actual_trajectory) # Using defined color
ax_lin_vel.plot(time_plot_vec_res, world_velocities_plot[2,:], label='$v_z$ Actual (World)', color='#9467bd')
if vx_ref_extended_plot.size > 0 :
    ax_lin_vel.plot(t_vec_sim_extended_plot, vx_ref_extended_plot, '--', label='$v_x$ Reference', color='#ff7f0e', alpha=0.8)
    ax_lin_vel.plot(t_vec_sim_extended_plot, vy_ref_extended_plot, '--', label='$v_y$ Reference', color=color_reference_trajectory, alpha=0.8) # Using defined color
    ax_lin_vel.plot(t_vec_sim_extended_plot, vz_ref_extended_plot, '--', label='$v_z$ Reference', color='#8c564b', alpha=0.8)
ax_lin_vel.set_ylabel('Velocity [m/s]'); ax_lin_vel.set_xlabel('Time [s]')
ax_lin_vel.legend(loc='best')
fig_lin_vel.savefig(OUT_DIR/'linear_velocities_vs_time.pdf', bbox_inches='tight')
fig_lin_vel.savefig(OUT_DIR/'linear_velocities_vs_time.png', bbox_inches='tight', dpi=300)

# Figure 6: Angular Velocities vs Time
fig_ang_vel, ax_ang_vel = plt.subplots(figsize=(10, 5))
ax_ang_vel.plot(time_plot_vec_res, np.rad2deg(x_history_log_arr[9,:]), label='p (Roll Rate)', color='#1f77b4')
ax_ang_vel.plot(time_plot_vec_res, np.rad2deg(x_history_log_arr[10,:]), label='q (Pitch Rate)', color=color_actual_trajectory) # Using defined color
ax_ang_vel.plot(time_plot_vec_res, np.rad2deg(x_history_log_arr[11,:]), label='r (Yaw Rate)', color='#9467bd')
ax_ang_vel.set_ylabel('Angular Velocity [deg/s]'); ax_ang_vel.set_xlabel('Time [s]')
ax_ang_vel.legend(loc='best')
fig_ang_vel.savefig(OUT_DIR/'angular_velocities_vs_time.pdf', bbox_inches='tight')
fig_ang_vel.savefig(OUT_DIR/'angular_velocities_vs_time.png', bbox_inches='tight', dpi=300)


# --- MODIFIED: Plotting Reachable Sets at Specific Time Instants (Figure 7) ---
if not detailed_snapshots_for_plotting:
    print("No data collected for specific FRS snapshot plots.")
else:
    print(f"\nGenerating {len(detailed_snapshots_for_plotting)} FRS snapshot plots (styled for consistency)...")

    # Use overall bounds from Figure 3 for consistency in axis limits
    # Ensure all_x_coords_fig3 etc. are defined before this point (they are, from Fig 3 plotting)
    if 'all_x_coords_fig3' in globals(): # Check if bounds from Fig3 are available
        xlim_reach = (np.min(all_x_coords_fig3)-0.5, np.max(all_x_coords_fig3)+0.5)
        ylim_reach = (np.min(all_y_coords_fig3)-0.5, np.max(all_y_coords_fig3)+0.5)
        zlim_reach = (min(0, np.min(all_z_coords_fig3))-0.2, np.max(all_z_coords_fig3)+0.5)
    else: # Fallback if Fig3 was not plotted or bounds not available
        print("Warning: Bounds from Figure 3 not available for FRS snapshots. Using trajectory history bounds.")
        xlim_reach = (np.min(x_history_log_arr[0])-0.5, np.max(x_history_log_arr[0])+0.5) if x_history_log_arr.size > 0 else (-1,1)
        ylim_reach = (np.min(x_history_log_arr[1])-0.5, np.max(x_history_log_arr[1])+0.5) if x_history_log_arr.size > 0 else (-1,1)
        zlim_reach = (min(0,np.min(x_history_log_arr[2]))-0.2, np.max(x_history_log_arr[2])+0.5) if x_history_log_arr.size > 0 else (0,1)


    fig_reach_snapshots, axs_reach = plt.subplots(1, len(detailed_snapshots_for_plotting),
                                                  figsize=(6 * len(detailed_snapshots_for_plotting), 6),
                                                  subplot_kw={'projection': '3d'})
    if len(detailed_snapshots_for_plotting) == 1:
        axs_reach = [axs_reach] # Ensure axs_reach is iterable
        
    fig_reach_snapshots.subplots_adjust(wspace=0.3, top=0.75) # Adjusted top for suptitle/legend

    # Master list for handles and labels for the figure-level legend
    all_handles_for_fig_legend_f7 = []
    all_labels_for_fig_legend_f7 = []
    
    max_n_ticks_f7 = 4 # Define max number of ticks for Figure 7 plots

    for i_snap, snap_data in enumerate(detailed_snapshots_for_plotting):
        ax = axs_reach[i_snap]
        time_val_snap = snap_data['time_actual']
        traj_hist_snap_arr = np.array(snap_data['trajectory_history']).T
        frs_sets_snap = snap_data['frs_at_iteration']
        current_drone_state_snap = snap_data['current_drone_state']
        obstacles_snap_plot_f7 = snap_data['obstacles']

        ax.set_title(f"t = {time_val_snap:.2f} s")

        current_step_index_in_history = int(round(time_val_snap / Ts_mpc))

        # Plot trajectory history (Actual Trajectory)
        ax.plot(traj_hist_snap_arr[0, :current_step_index_in_history+1],
                traj_hist_snap_arr[1, :current_step_index_in_history+1],
                traj_hist_snap_arr[2, :current_step_index_in_history+1],
                color=color_actual_trajectory, label='Trajectory')

        # Plot global reference trajectory
        ref_idx_snap = min(current_step_index_in_history, global_pos_ref.shape[1] -1)
        if ref_idx_snap >=0 : # Ensure there is reference data to plot
            ax.plot(global_pos_ref[0, :ref_idx_snap+1],
                    global_pos_ref[1, :ref_idx_snap+1],
                    global_pos_ref[2, :ref_idx_snap+1],
                    color=color_reference_trajectory, linestyle='--', label='Reference')

        # Plot obstacles with consistent colors
        for i_obs_snap_plot, obs_z_plot in enumerate(obstacles_snap_plot_f7):
            obs_face_color_snap = obs_colors_list_live[i_obs_snap_plot % len(obs_colors_list_live)]
            # Pass None for label_str to plot_zonotope_hull_3d for obstacles, as we create proxy artists for legend
            plot_zonotope_hull_3d(ax, obs_z_plot, facecolor=obs_face_color_snap, edgecolor='k', alpha=0.4, label_str=None)
            # Add to legend only once per unique obstacle label (from the first snapshot's processing)
            if i_snap == 0:
                label_text = f'Obstacle {i_obs_snap_plot+1}'
                if label_text not in all_labels_for_fig_legend_f7:
                    all_handles_for_fig_legend_f7.append(plt.Rectangle((0,0),1,1,fc=obs_face_color_snap, alpha=0.4, ec='k'))
                    all_labels_for_fig_legend_f7.append(label_text)

        # Plot the FRS sets with collision-dependent coloring
        for k_frs_plot, frs_zono_plot_item in enumerate(frs_sets_snap):
            collides_in_snapshot = any_zonotope_intersects_obstacles(frs_zono_plot_item, obstacles_snap_plot_f7)
            color_frs_snap = 'orangered' if collides_in_snapshot else 'deepskyblue'
            alpha_frs_snap = 0.15 if collides_in_snapshot else 0.1
            # Pass None for label_str to plot_zonotope_hull_3d for FRS, as we create proxy artists for legend
            plot_zonotope_hull_3d(ax, frs_zono_plot_item, facecolor=color_frs_snap, edgecolor='lightsteelblue', alpha=alpha_frs_snap, label_str=None)

        # Add Reachable Set legend entry (from the first snapshot's processing)
        if i_snap == 0 and frs_sets_snap:
            label_text_frs = f'Reachable Set (N={N_reach})' 
            if label_text_frs not in all_labels_for_fig_legend_f7:
                all_handles_for_fig_legend_f7.append(plt.Rectangle((0,0),1,1,fc='deepskyblue', alpha=0.1, ec='lightsteelblue')) 
                all_labels_for_fig_legend_f7.append(label_text_frs)

        # Plot current drone position, start, and target
        ax.scatter(*current_drone_state_snap[:3], color='black', s=50, marker='D', edgecolor='white', label='Drone Pos.')
        ax.scatter(*x_init, s=100, c='lime', marker='o', edgecolor='k', label='Start', depthshade=False)
        ax.scatter(*x_final, s=150, c='red', marker='*', edgecolor='k', label='Target', depthshade=False)

        ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]"); ax.set_zlabel("Z [m]")
        ax.set_xlim(xlim_reach)
        ax.set_ylim(ylim_reach)
        ax.set_zlim(zlim_reach)
        ax.view_init(elev=30, azim=0)

        # MODIFIED: Reduce number of ticks
        ax.xaxis.set_major_locator(ticker.MaxNLocator(max_n_ticks_f7))
        ax.yaxis.set_major_locator(ticker.MaxNLocator(max_n_ticks_f7))
        ax.zaxis.set_major_locator(ticker.MaxNLocator(max_n_ticks_f7))


        # Collect unique handles and labels from the first subplot for the figure legend
        if i_snap == 0:
            handles_ax_f7, labels_ax_f7 = ax.get_legend_handles_labels()
            unwanted_labels = {"Zono (AABB)", "Zono (AABB Fallback)", "Zono (Point)"} 

            for h, l_ax in zip(handles_ax_f7, labels_ax_f7):
                if l_ax not in all_labels_for_fig_legend_f7 and l_ax not in unwanted_labels:
                    all_handles_for_fig_legend_f7.append(h)
                    all_labels_for_fig_legend_f7.append(l_ax)
    
    # Create a single figure-level legend using the master lists
    if all_labels_for_fig_legend_f7:
        by_label_reach = OrderedDict(zip(all_labels_for_fig_legend_f7, all_handles_for_fig_legend_f7))
        fig_reach_snapshots.legend(by_label_reach.values(), by_label_reach.keys(),
                                   loc='upper center', bbox_to_anchor=(0.5, 0.98 if len(detailed_snapshots_for_plotting) > 1 else 1.02), 
                                   ncol=min(4, len(by_label_reach)), framealpha=0.9)

    fig_reach_snapshots.savefig(OUT_DIR/'frs_snapshots_styled.pdf', bbox_inches='tight')
    fig_reach_snapshots.savefig(OUT_DIR/'frs_snapshots_styled.png', bbox_inches='tight', dpi=300)
    print(f"  Saved styled FRS snapshots to {OUT_DIR}")

plt.show() # Assuming this is at the end of your full script