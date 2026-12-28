// SOLARIS RIFT — From-Scratch 3D Raymarched Canyon Flight-Shooter (CGIG)
// Pure freestanding C11 -> clang/wasm-ld -> WASM. Zero libc, zero libs, zero assets.
// Framebuffer: 480 x 270 RGBA8888 (little-endian 0xAABBGGRR), upscaled crisp to 960 x 540.

#include <stdint.h>
#include "font.h"

#define WASM_EXPORT(name) __attribute__((export_name(name)))

#define FB_W 480
#define FB_H 270
#define FB_PIXELS (FB_W * FB_H)
#define MAX_SOUNDS 16

#define MAX_GATES 12
#define MAX_DRONES 16
#define MAX_BOLTS 24
#define MAX_EBOLTS 24
#define MAX_EXP 12

#define DRONE_SCOUT 0
#define DRONE_PRISM 1
#define DRONE_TITAN 2

#define SFX_LASER 1
#define SFX_GATE  2
#define SFX_BOOM  3
#define SFX_HIT   4
#define SFX_BOOST 5
#define SFX_BOSS  6
#define SFX_QUAL  7

#define SEA_Y -2.35f
#define PI_F  3.14159265f
#define TAU_F 6.28318531f

// ── Static Freestanding Memory ──────────────────────────────────────────────
static uint32_t fb[FB_PIXELS];
static int32_t  sounds[MAX_SOUNDS * 4];
static int32_t  sound_count;

// Input bitmask: 0=L 1=R 2=U 3=D 4=Fire 5=Boost
static uint32_t rng_state;
static uint32_t tick_count;
static uint32_t frame_count;
static int32_t  quality; // 1=FAST, 2=HIGH, 3=ULTRA SWEAT
static int32_t  paused;
static int32_t  game_over;
static int32_t  score;
static int32_t  combo;
static int32_t  combo_timer;
static int32_t  sector;
static int32_t  next_boss_dist;
static int32_t  hull;
static int32_t  max_hull;
static float    overdrive; // 0..100
static int32_t  boosting;
static int32_t  fire_cd;
static int32_t  fire_side;
static int32_t  hit_flash;
static int32_t  gate_flash;
static float    shake;
static int32_t  mouse_down_l;
static int32_t  mouse_down_r;
static int32_t  mouse_active;
static float    mouse_tx;
static float    mouse_ty;
static uint32_t last_sim_hash;
static uint32_t last_fb_hash;

// Player / Camera state
static float    p_x, p_y, p_z;
static float    p_vx, p_vy;
static float    p_spd;
static float    p_roll;
static float    p_pitch;
static float    cam_x, cam_y, cam_z;

// Chrono-Gates (SoA)
static uint8_t  gt_alive[MAX_GATES];
static float    gt_x[MAX_GATES], gt_y[MAX_GATES], gt_z[MAX_GATES];
static float    gt_r[MAX_GATES], gt_rot[MAX_GATES];
static float    next_gate_z;

// Sentinel Drones (SoA)
static uint8_t  dr_alive[MAX_DRONES];
static uint8_t  dr_kind[MAX_DRONES];
static float    dr_x[MAX_DRONES], dr_y[MAX_DRONES], dr_z[MAX_DRONES];
static float    dr_phase[MAX_DRONES];
static int32_t  dr_hp[MAX_DRONES], dr_max_hp[MAX_DRONES];
static int32_t  dr_cd[MAX_DRONES];
static int32_t  dr_flash[MAX_DRONES];
static float    next_drone_z;
static int32_t  boss_active_idx;

// Player Bolts
static uint8_t  bl_alive[MAX_BOLTS];
static float    bl_x[MAX_BOLTS], bl_y[MAX_BOLTS], bl_z[MAX_BOLTS];
static float    bl_vx[MAX_BOLTS], bl_vy[MAX_BOLTS], bl_vz[MAX_BOLTS];
static int32_t  bl_life[MAX_BOLTS];

// Enemy Orbs
static uint8_t  eb_alive[MAX_EBOLTS];
static float    eb_x[MAX_EBOLTS], eb_y[MAX_EBOLTS], eb_z[MAX_EBOLTS];
static float    eb_vx[MAX_EBOLTS], eb_vy[MAX_EBOLTS], eb_vz[MAX_EBOLTS];
static int32_t  eb_life[MAX_EBOLTS];

// Dynamic Point-Light Explosions
static uint8_t  ex_alive[MAX_EXP];
static float    ex_x[MAX_EXP], ex_y[MAX_EXP], ex_z[MAX_EXP];
static float    ex_r[MAX_EXP];
static int32_t  ex_life[MAX_EXP], ex_max_life[MAX_EXP];
static uint8_t  ex_kind[MAX_EXP]; // 0=fire, 1=cyan/gold gate

// Per-frame culled visibility indices
static int32_t  vis_gt[MAX_GATES], vis_gt_n;
static int32_t  vis_dr[MAX_DRONES], vis_dr_n;
static int32_t  vis_bl[MAX_BOLTS], vis_bl_n;
static int32_t  vis_eb[MAX_EBOLTS], vis_eb_n;
static int32_t  vis_ex[MAX_EXP], vis_ex_n;

// Precomputed per-frame camera basis & ship world coordinates
static float    c_fwd_x, c_fwd_y, c_fwd_z;
static float    c_rt_x,  c_rt_y,  c_rt_z;
static float    c_up_x,  c_up_y,  c_up_z;
static float    s_cr, s_sr, s_cp, s_sp;
static float    g_time;
static float    g_fov_scale;
static float    g_cam_x, g_cam_y, g_cam_z;
static float    g_sun_x, g_sun_y, g_sun_z;

// Ordered 4x4 Bayer dither matrix (0..15)
static const float BAYER4[16] = {
     0.0f/16.0f,  8.0f/16.0f,  2.0f/16.0f, 10.0f/16.0f,
    12.0f/16.0f,  4.0f/16.0f, 14.0f/16.0f,  6.0f/16.0f,
     3.0f/16.0f, 11.0f/16.0f,  1.0f/16.0f,  9.0f/16.0f,
    15.0f/16.0f,  7.0f/16.0f, 13.0f/16.0f,  5.0f/16.0f
};

// ── Pure Deterministic IEEE-754 Math (Zero libc/libm) ───────────────────────
static inline uint32_t xorshift32(void) {
    uint32_t x = rng_state;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    rng_state = x;
    return x;
}
static inline float rand_f32(void) {
    return (float)(xorshift32() & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}
static inline float f_abs(float x) { return x < 0.0f ? -x : x; }
static inline float f_min(float a, float b) { return a < b ? a : b; }
static inline float f_max(float a, float b) { return a > b ? a : b; }
static inline float f_clamp(float x, float lo, float hi) { return f_min(f_max(x, lo), hi); }
static inline float f_sqrt(float x) { return x <= 0.0f ? 0.0f : __builtin_sqrtf(x); }
static inline int32_t i_min(int32_t a, int32_t b) { return a < b ? a : b; }
static inline int32_t i_max(int32_t a, int32_t b) { return a > b ? a : b; }

static inline float f_sin(float x) {
    float k = (float)((int32_t)(x * (1.0f / TAU_F) + (x >= 0.0f ? 0.5f : -0.5f)));
    x -= k * TAU_F;
    if (x > PI_F) x -= TAU_F;
    if (x < -PI_F) x += TAU_F;
    if (x > 1.5707963f) x = PI_F - x;
    else if (x < -1.5707963f) x = -PI_F - x;
    float x2 = x * x;
    return x * (1.0f + x2 * (-0.16666667f + x2 * (0.008333333f - x2 * 0.0001984127f)));
}
static inline float f_cos(float x) { return f_sin(x + 1.5707963f); }

static inline float f_pow16(float x) {
    float a = x * x;
    a = a * a;
    a = a * a;
    return a * a;
}

static inline float f_pow4(float x) {
    float a = x * x;
    return a * a;
}

static inline float f_floor(float x) {
    int32_t i = (int32_t)x;
    return (float)(x < (float)i ? i - 1 : i);
}

static inline float f_mod(float x, float m) {
    return x - f_floor(x / m) * m;
}

static inline float f_smoothstep(float e0, float e1, float x) {
    float t = f_clamp((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

static inline uint32_t fnv_u32(uint32_t h, uint32_t v) {
    h ^= v & 0xFFu; h *= 0x01000193u;
    h ^= (v >> 8) & 0xFFu; h *= 0x01000193u;
    h ^= (v >> 16) & 0xFFu; h *= 0x01000193u;
    h ^= (v >> 24) & 0xFFu; h *= 0x01000193u;
    return h;
}
static inline uint32_t f32_bits(float f) {
    union { float f; uint32_t u; } u;
    u.f = f;
    return u.u;
}
static inline uint32_t rgba(uint32_t r, uint32_t g, uint32_t b, uint32_t a) {
    return (a << 24) | (b << 16) | (g << 8) | r;
}

static inline void push_sound(int32_t kind, int32_t pitch, int32_t vol, int32_t pan) {
    if (sound_count >= MAX_SOUNDS) return;
    int32_t b = sound_count * 4;
    sounds[b] = kind; sounds[b + 1] = pitch; sounds[b + 2] = vol; sounds[b + 3] = pan;
    sound_count++;
}

// ── Procedural Canyon Geometry ──────────────────────────────────────────────
static inline float canyon_cx(float z) {
    return f_sin(z * 0.042f) * 2.9f + f_sin(z * 0.105f + 1.1f) * 1.15f;
}
static inline float canyon_hw(float z) {
    return 4.9f + f_sin(z * 0.081f + 0.6f) * 0.95f;
}

// Returns signed distance to static canyon walls, terraces, arches & pylons.
// Also outputs mat id: 1=canyon wall, 2=arch, 3=pylon
static float map_canyon(float x, float y, float z, int32_t *out_mat) {
    float cx = canyon_cx(z);
    float hw = canyon_hw(z);
    float lx = x - cx;
    float ax = f_abs(lx);

    // Sculpted terraced canyon walls with crisp obsidian contrast
    float wall_rip = f_sin(z * 0.28f + y * 0.72f) * 0.36f + f_sin(z * 0.65f - y * 0.40f) * 0.14f;
    float terrace = f_sin(y * 1.55f + z * 0.08f) * 0.20f;
    float d_wall = hw - ax + wall_rip + terrace;
    d_wall += (y - 0.6f) * 0.14f;

    float d = d_wall;
    int32_t mat = 1;

    // Periodic Rift Arches every 28m spanning across the canyon
    float az = f_mod(z + 14.0f, 28.0f) - 14.0f;
    float arch_r = hw + 0.55f;
    float ad = f_sqrt(lx * lx + (y - 1.0f) * (y - 1.0f)) - arch_r;
    float d_arch = f_max(f_abs(ad) - 0.48f, f_abs(az) - 0.68f);
    if (y > -1.4f && d_arch < d) { d = d_arch; mat = 2; }

    // Alternating Crystal Pylons rising from the obsidian sea (kept off camera center)
    float pz_cell = f_floor((z + 12.0f) / 24.0f);
    float pz = f_mod(z + 12.0f, 24.0f) - 12.0f;
    float side = (f_mod(pz_cell, 2.0f) < 1.0f) ? -1.0f : 1.0f;
    float px = lx - side * (hw * 0.66f);
    float p_rad = 0.48f + f_max(0.0f, (0.4f - y) * 0.10f);
    float d_pylon = f_max(f_sqrt(px * px + pz * pz) - p_rad, y - 3.4f);
    if (d_pylon < d) { d = d_pylon; mat = 3; }

    if (out_mat) *out_mat = mat;
    return d;
}

// Fast distance-only query for soft shadows & reflections
static inline float map_canyon_d(float x, float y, float z) {
    int32_t m;
    return map_canyon(x, y, z, &m);
}

// Player Interceptor SDF in world space (rotated by roll & pitch)
static float map_ship(float wx, float wy, float wz) {
    float dx = wx - p_x;
    float dy = wy - p_y;
    float dz = wz - p_z;
    // Quick bounding sphere cull (covers swept delta wingtips ~1.98m radius)
    if (dx * dx + dy * dy + dz * dz > 4.20f) return 10.0f;

    // Rotate into ship local frame (inverse roll around Z, pitch around X)
    float rx =  dx * s_cr + dy * s_sr;
    float ry = -dx * s_sr + dy * s_cr;
    float lx = rx;
    float ly = ry * s_cp - dz * s_sp;
    float lz = ry * s_sp + dz * s_cp;

    // Fuselage (sleek dark titanium interceptor)
    float f_rad = f_clamp(0.26f - lz * 0.14f, 0.05f, 0.36f);
    float ax = f_abs(lx), ay = f_abs(ly);
    float d_body = f_max(f_max(ax - f_rad, ay - f_rad * 0.52f), f_abs(lz) - 0.92f);

    // Swept delta wings (wide crisp silhouette)
    float wing_z = lz + ax * 0.62f + 0.22f;
    float d_wing = f_max(f_max(ax - 1.35f, ay - 0.09f), f_abs(wing_z) - 0.38f);

    // Twin canted vertical tail fins
    float d_fin = f_max(f_max(f_abs(ax - 0.36f) - 0.045f, f_abs(ly - 0.22f) - 0.22f), f_abs(lz + 0.58f) - 0.26f);

    return f_min(f_min(d_body, d_wing), d_fin);
}

// ── Entity Spawning ─────────────────────────────────────────────────────────
static void spawn_explosion(float x, float y, float z, float r, uint8_t kind) {
    for (int32_t i = 0; i < MAX_EXP; i++) {
        if (!ex_alive[i]) {
            ex_alive[i] = 1;
            ex_x[i] = x; ex_y[i] = y; ex_z[i] = z;
            ex_r[i] = r; ex_kind[i] = kind;
            ex_life[i] = kind ? 18 : 28;
            ex_max_life[i] = ex_life[i];
            return;
        }
    }
}

static void spawn_gate_at(float z) {
    for (int32_t i = 0; i < MAX_GATES; i++) {
        if (!gt_alive[i]) {
            float cx = canyon_cx(z);
            float hw = canyon_hw(z);
            gt_alive[i] = 1;
            gt_x[i] = cx + (rand_f32() * 2.0f - 1.0f) * (hw * 0.38f);
            gt_y[i] = -0.55f + (rand_f32() * 2.0f - 1.0f) * 1.15f;
            gt_z[i] = z;
            gt_r[i] = 1.65f;
            gt_rot[i] = rand_f32() * TAU_F;
            return;
        }
    }
}

static void spawn_drone_at(float z, uint8_t kind) {
    for (int32_t i = 0; i < MAX_DRONES; i++) {
        if (!dr_alive[i]) {
            float cx = canyon_cx(z);
            float hw = canyon_hw(z);
            dr_alive[i] = 1;
            dr_kind[i] = kind;
            dr_x[i] = cx + (kind == DRONE_TITAN ? 0.0f : (rand_f32() * 2.0f - 1.0f) * (hw * 0.42f));
            dr_y[i] = kind == DRONE_TITAN ? 0.25f : (-0.3f + (rand_f32() * 2.0f - 1.0f) * 1.25f);
            dr_z[i] = z;
            dr_phase[i] = rand_f32() * TAU_F;
            dr_max_hp[i] = (kind == DRONE_TITAN) ? (22 + sector * 6) : ((kind == DRONE_PRISM) ? 3 : 1);
            dr_hp[i] = dr_max_hp[i];
            dr_cd[i] = 45 + (int32_t)(rand_f32() * 55.0f);
            dr_flash[i] = 0;
            if (kind == DRONE_TITAN) {
                boss_active_idx = i;
                push_sound(SFX_BOSS, 120, 85, 0);
            }
            return;
        }
    }
}

// ── Simulation Step (Fixed 60 Hz) ───────────────────────────────────────────
static void sim_step_once(uint32_t input_mask) {
    tick_count++;
    if (game_over) return;

    float in_x = 0.0f, in_y = 0.0f;
    if (input_mask & 1u) in_x -= 1.0f;
    if (input_mask & 2u) in_x += 1.0f;
    if (input_mask & 4u) in_y += 1.0f;
    if (input_mask & 8u) in_y -= 1.0f;
    if (mouse_active) {
        in_x = f_clamp((mouse_tx - p_x) * 0.85f, -1.0f, 1.0f);
        in_y = f_clamp((mouse_ty - p_y) * 0.85f, -1.0f, 1.0f);
    }
    int32_t want_fire  = (input_mask & 16u) || mouse_down_l;
    int32_t want_boost = (input_mask & 32u) || mouse_down_r;

    if (want_boost && overdrive > (boosting ? 0.5f : 18.0f)) {
        if (!boosting) push_sound(SFX_BOOST, 220, 60, 0);
        boosting = 1;
        overdrive = f_max(0.0f, overdrive - 0.55f);
    } else {
        boosting = 0;
        overdrive = f_min(100.0f, overdrive + 0.08f);
    }

    float target_spd = (0.46f + f_min(0.32f, p_z * 0.00009f)) * (boosting ? 1.65f : 1.0f);
    p_spd += (target_spd - p_spd) * 0.12f;

    // Gentle canyon steering assist so player tracks curves smoothly
    float cx_now = canyon_cx(p_z);
    float cx_ahead = canyon_cx(p_z + 2.5f);
    float curve_drift = (cx_ahead - cx_now) * 0.15f;

    p_vx = p_vx * 0.80f + (in_x * 0.18f + curve_drift) * 0.20f;
    p_vy = p_vy * 0.80f + (in_y * 0.14f) * 0.20f;
    p_x += p_vx;
    p_y += p_vy;
    p_z += p_spd;

    // Clamp to canyon walls & sea surface (soft scrape instead of instant trap)
    float hw = canyon_hw(p_z) - 1.15f;
    float cx = canyon_cx(p_z);
    if (p_x < cx - hw) { p_x = cx - hw; p_vx = 0.0f; }
    if (p_x > cx + hw) { p_x = cx + hw; p_vx = 0.0f; }
    if (p_y < SEA_Y + 0.85f) { p_y = SEA_Y + 0.85f; p_vy = 0.0f; }
    if (p_y > 2.45f) { p_y = 2.45f; p_vy = 0.0f; }

    p_roll += (-p_vx * 3.1f - p_roll) * 0.18f;
    p_pitch += (p_vy * 2.1f - p_pitch) * 0.18f;

    // Chase camera follows smoothly behind player
    cam_x += (p_x * 0.72f + cx * 0.28f - cam_x) * 0.14f;
    cam_y += (p_y * 0.75f + 0.95f - cam_y) * 0.14f;
    cam_z = p_z - (boosting ? 3.55f : 3.25f);

    if (hit_flash > 0) hit_flash--;
    if (gate_flash > 0) gate_flash--;
    if (shake > 0.0f) shake = f_max(0.0f, shake - 0.06f);
    if (combo_timer > 0) {
        combo_timer--;
        if (combo_timer == 0) combo = 1;
    }

    int32_t dist_m = (int32_t)(p_z * 2.5f);
    sector = 1 + dist_m / 600;
    if (tick_count % 6 == 0) score += combo;

    // Twin Plasma Fire
    if (fire_cd > 0) fire_cd--;
    if (want_fire && fire_cd == 0) {
        fire_cd = boosting ? 5 : 7;
        fire_side = !fire_side;
        for (int32_t i = 0; i < MAX_BOLTS; i++) {
            if (!bl_alive[i]) {
                bl_alive[i] = 1;
                float side_off = fire_side ? 0.55f : -0.55f;
                bl_x[i] = p_x + side_off * f_cos(p_roll);
                bl_y[i] = p_y + side_off * f_sin(p_roll);
                bl_z[i] = p_z + 0.85f;
                bl_vx[i] = (cx_ahead - cx_now) * 0.14f + p_vx * 0.22f;
                bl_vy[i] = p_vy * 0.22f;
                bl_vz[i] = p_spd + 1.85f;
                bl_life[i] = 48;
                push_sound(SFX_LASER, fire_side ? 760 : 710, 22, fire_side ? 35 : -35);
                break;
            }
        }
    }

    // Spawn ahead
    while (next_gate_z < p_z + 95.0f) {
        spawn_gate_at(next_gate_z);
        next_gate_z += 23.0f + rand_f32() * 9.0f;
    }
    while (next_drone_z < p_z + 88.0f) {
        if (boss_active_idx < 0 && dist_m >= next_boss_dist) {
            spawn_drone_at(p_z + 52.0f, DRONE_TITAN);
            next_boss_dist += 1500;
        } else {
            uint8_t k = (rand_f32() < 0.36f) ? DRONE_PRISM : DRONE_SCOUT;
            spawn_drone_at(next_drone_z, k);
        }
        next_drone_z += f_max(11.0f, 19.0f - (float)sector * 0.7f) + rand_f32() * 8.0f;
    }

    // Update Chrono-Gates
    for (int32_t i = 0; i < MAX_GATES; i++) {
        if (!gt_alive[i]) continue;
        gt_rot[i] += 0.045f;
        if (gt_z[i] < cam_z - 2.0f) { gt_alive[i] = 0; continue; }
        float dz = f_abs(gt_z[i] - p_z);
        if (dz < 0.9f) {
            float dx = gt_x[i] - p_x, dy = gt_y[i] - p_y;
            if (dx * dx + dy * dy < gt_r[i] * gt_r[i]) {
                gt_alive[i] = 0;
                combo = i_min(8, combo + 1);
                combo_timer = 320;
                score += 150 * combo;
                overdrive = f_min(100.0f, overdrive + 25.0f);
                gate_flash = 14;
                spawn_explosion(p_x, p_y, p_z + 1.2f, 2.2f, 1);
                push_sound(SFX_GATE, 460 + combo * 75, 55, 0);
            }
        }
    }

    // Update Drones & Boss
    for (int32_t i = 0; i < MAX_DRONES; i++) {
        if (!dr_alive[i]) continue;
        if (dr_flash[i] > 0) dr_flash[i]--;
        dr_phase[i] += 0.04f;
        if (dr_kind[i] == DRONE_TITAN) {
            // Titan tracks ahead of player
            float tz = p_z + 24.0f;
            dr_z[i] += (tz - dr_z[i]) * 0.14f;
            float tcx = canyon_cx(dr_z[i]);
            dr_x[i] = tcx + f_sin(dr_phase[i] * 0.85f) * 2.4f;
            dr_y[i] = 0.25f + f_cos(dr_phase[i] * 1.15f) * 1.1f;
        } else {
            dr_x[i] += f_sin(dr_phase[i]) * 0.045f;
            dr_y[i] += f_cos(dr_phase[i] * 1.3f) * 0.025f;
            if (dr_z[i] < cam_z - 2.0f) { dr_alive[i] = 0; continue; }
        }

        // Enemy fire
        if (dr_kind[i] != DRONE_SCOUT && dr_z[i] > p_z + 8.0f && dr_z[i] < p_z + 52.0f) {
            dr_cd[i]--;
            if (dr_cd[i] <= 0) {
                dr_cd[i] = (dr_kind[i] == DRONE_TITAN) ? 34 : 85;
                for (int32_t k = 0; k < MAX_EBOLTS; k++) {
                    if (!eb_alive[k]) {
                        float dx = p_x - dr_x[i], dy = p_y - dr_y[i], dz = (p_z + 2.0f) - dr_z[i];
                        float len = f_max(0.1f, f_sqrt(dx * dx + dy * dy + dz * dz));
                        float s = (dr_kind[i] == DRONE_TITAN) ? 0.58f : 0.42f;
                        eb_alive[k] = 1;
                        eb_x[k] = dr_x[i]; eb_y[k] = dr_y[i]; eb_z[k] = dr_z[i] - 0.8f;
                        eb_vx[k] = (dx / len) * s; eb_vy[k] = (dy / len) * s; eb_vz[k] = (dz / len) * s;
                        eb_life[k] = 110;
                        break;
                    }
                }
            }
        }

        // Player-drone collision
        float cr = (dr_kind[i] == DRONE_TITAN) ? 2.1f : 1.05f;
        float dx = dr_x[i] - p_x, dy = dr_y[i] - p_y, dz = dr_z[i] - p_z;
        if (dx * dx + dy * dy + dz * dz < cr * cr) {
            if (boosting) {
                // Phase-Boost rams straight through drones!
                dr_hp[i] -= 10;
                dr_flash[i] = 6;
                if (dr_hp[i] <= 0) {
                    if (dr_kind[i] == DRONE_TITAN) { boss_active_idx = -1; score += 1500 * combo; }
                    else score += 120 * combo;
                    dr_alive[i] = 0;
                    spawn_explosion(dr_x[i], dr_y[i], dr_z[i], 3.2f, 0);
                    push_sound(SFX_BOOM, 110, 75, 0);
                    shake = 0.55f;
                }
            } else {
                hull = i_max(0, hull - (dr_kind[i] == DRONE_TITAN ? 35 : 22));
                hit_flash = 16;
                shake = 0.8f;
                combo = 1;
                if (dr_kind[i] != DRONE_TITAN) dr_alive[i] = 0;
                spawn_explosion(p_x, p_y, p_z + 0.5f, 2.4f, 0);
                push_sound(SFX_HIT, 130, 80, 0);
                if (hull <= 0) game_over = 1;
            }
        }
    }

    // Update Player Bolts + Drone Hits
    for (int32_t i = 0; i < MAX_BOLTS; i++) {
        if (!bl_alive[i]) continue;
        bl_x[i] += bl_vx[i]; bl_y[i] += bl_vy[i]; bl_z[i] += bl_vz[i];
        bl_life[i]--;
        if (bl_life[i] <= 0 || bl_z[i] > p_z + 75.0f) { bl_alive[i] = 0; continue; }
        for (int32_t j = 0; j < MAX_DRONES; j++) {
            if (!dr_alive[j]) continue;
            float hr = (dr_kind[j] == DRONE_TITAN) ? 2.25f : 1.15f;
            float dx = bl_x[i] - dr_x[j], dy = bl_y[i] - dr_y[j], dz = bl_z[i] - dr_z[j];
            if (dx * dx + dy * dy + dz * dz < hr * hr) {
                bl_alive[i] = 0;
                dr_hp[j]--;
                dr_flash[j] = 5;
                if (dr_hp[j] <= 0) {
                    int32_t is_boss = (dr_kind[j] == DRONE_TITAN);
                    if (is_boss) { boss_active_idx = -1; score += 1500 * combo; hull = i_min(max_hull, hull + 25); }
                    else score += (dr_kind[j] == DRONE_PRISM ? 220 : 120) * combo;
                    overdrive = f_min(100.0f, overdrive + (is_boss ? 50.0f : 10.0f));
                    dr_alive[j] = 0;
                    spawn_explosion(dr_x[j], dr_y[j], dr_z[j], is_boss ? 5.2f : 2.8f, 0);
                    push_sound(SFX_BOOM, is_boss ? 85 : 155, is_boss ? 90 : 60, 0);
                    shake = f_max(shake, is_boss ? 0.9f : 0.35f);
                } else {
                    spawn_explosion(bl_x[i], bl_y[i], bl_z[i], 1.1f, 1);
                }
                break;
            }
        }
    }

    // Update Enemy Orbs
    for (int32_t i = 0; i < MAX_EBOLTS; i++) {
        if (!eb_alive[i]) continue;
        eb_x[i] += eb_vx[i]; eb_y[i] += eb_vy[i]; eb_z[i] += eb_vz[i];
        eb_life[i]--;
        if (eb_life[i] <= 0 || eb_z[i] < cam_z - 2.0f) { eb_alive[i] = 0; continue; }
        float dx = eb_x[i] - p_x, dy = eb_y[i] - p_y, dz = eb_z[i] - p_z;
        if (dx * dx + dy * dy + dz * dz < 0.85f * 0.85f) {
            eb_alive[i] = 0;
            if (!boosting) {
                hull = i_max(0, hull - 14);
                hit_flash = 14; shake = 0.6f; combo = 1;
                push_sound(SFX_HIT, 160, 75, 0);
                spawn_explosion(p_x, p_y, p_z + 0.4f, 1.8f, 0);
                if (hull <= 0) game_over = 1;
            }
        }
    }

    // Update Explosions
    for (int32_t i = 0; i < MAX_EXP; i++) {
        if (!ex_alive[i]) continue;
        ex_life[i]--;
        if (ex_life[i] <= 0) ex_alive[i] = 0;
    }
}

// ── 3D Raymarching Shader Core ─────────────────────────────────────────────
static inline void shade_sky(float dx, float dy, float dz, float *rr, float *gg, float *bb) {
    float h = f_clamp(dy * 1.65f, 0.0f, 1.0f);
    // Deep dramatic indigo zenith -> rich magenta dusk -> warm ember horizon
    float ih = 1.0f - h;
    float r = 0.012f + ih * ih * 0.42f;
    float g = 0.016f + ih * ih * 0.085f;
    float b = 0.055f + ih * 0.18f;

    // Synthwave segmented solar disc directly down the canyon
    if (dy > -0.02f && dy < 0.45f) {
        float sun_dot = f_max(0.0f, dx * g_sun_x + dy * g_sun_y + dz * g_sun_z);
        if (sun_dot > 0.968f) {
            float disc = f_smoothstep(0.968f, 0.975f, sun_dot);
            float stripe = f_sin(dy * 180.0f + g_time * 0.5f);
            float cut = (dy < 0.18f && stripe < -0.22f) ? 0.0f : 1.0f;
            float s = disc * cut;
            float grad = f_clamp((dy - 0.02f) * 3.8f, 0.0f, 1.0f);
            r += s * 1.35f;
            g += s * (0.18f + grad * 0.72f);
            b += s * (0.12f + (1.0f - grad) * 0.26f);
        }
        float halo = f_pow4(sun_dot) * f_pow4(sun_dot);
        r += halo * 0.36f;
        g += halo * 0.09f;
        b += halo * 0.18f;
    }
    if (dy > 0.20f) {
        float sx = f_sin(dx * 95.0f + 1.3f) * f_sin(dz * 87.0f + dy * 112.0f);
        if (sx > 0.972f) {
            float st = (sx - 0.972f) * 28.0f * (dy - 0.20f);
            r += st * 0.8f; g += st * 0.9f; b += st * 1.15f;
        }
    }
    *rr = r; *gg = g; *bb = b;
}

static void eval_canyon_normal(float x, float y, float z, float *nx, float *ny, float *nz) {
    float e = 0.025f;
    float d0 = map_canyon_d(x + e, y - e, z - e);
    float d1 = map_canyon_d(x - e, y - e, z + e);
    float d2 = map_canyon_d(x - e, y + e, z - e);
    float d3 = map_canyon_d(x + e, y + e, z + e);
    float vx =  d0 - d1 - d2 + d3;
    float vy = -d0 - d1 + d2 + d3;
    float vz = -d0 + d1 - d2 + d3;
    float inv = 1.0f / f_max(1e-5f, f_sqrt(vx * vx + vy * vy + vz * vz));
    *nx = vx * inv; *ny = vy * inv; *nz = vz * inv;
}

static void eval_ship_normal(float x, float y, float z, float *nx, float *ny, float *nz) {
    float e = 0.015f;
    float vx = map_ship(x + e, y, z) - map_ship(x - e, y, z);
    float vy = map_ship(x, y + e, z) - map_ship(x, y - e, z);
    float vz = map_ship(x, y, z + e) - map_ship(x, y, z - e);
    float inv = 1.0f / f_max(1e-5f, f_sqrt(vx * vx + vy * vy + vz * vz));
    *nx = vx * inv; *ny = vy * inv; *nz = vz * inv;
}

static float soft_shadow(float ox, float oy, float oz, float dx, float dy, float dz) {
    float res = 1.0f;
    float t = 0.25f;
    for (int32_t i = 0; i < 10; i++) {
        float d = map_canyon_d(ox + dx * t, oy + dy * t, oz + dz * t);
        if (d < 0.02f) return 0.12f;
        res = f_min(res, 6.0f * d / t);
        t += f_clamp(d, 0.30f, 2.5f);
        if (t > 14.0f) break;
    }
    return f_clamp(res, 0.12f, 1.0f);
}

static void shade_canyon_hit(float hx, float hy, float hz, float rdx, float rdy, float rdz,
                             int32_t mat, float t_dist, int32_t do_shadow,
                             float *rr, float *gg, float *bb) {
    float nx, ny, nz;
    eval_canyon_normal(hx, hy, hz, &nx, &ny, &nz);

    float ndl = f_max(0.0f, nx * g_sun_x + ny * g_sun_y + nz * g_sun_z);
    float sh = (do_shadow && ndl > 0.01f) ? soft_shadow(hx + nx * 0.06f, hy + ny * 0.06f, hz + nz * 0.06f, g_sun_x, g_sun_y, g_sun_z) : 1.0f;
    float diff = ndl * sh;

    // Specular reflection half-vector
    float hxv = g_sun_x - rdx, hyv = g_sun_y - rdy, hzv = g_sun_z - rdz;
    float hlen = 1.0f / f_max(1e-5f, f_sqrt(hxv * hxv + hyv * hyv + hzv * hzv));
    float spec = f_pow16(f_max(0.0f, nx * hxv * hlen + ny * hyv * hlen + nz * hzv * hlen)) * sh;

    float fres = f_pow4(1.0f - f_clamp(-(nx * rdx + ny * rdy + nz * rdz), 0.0f, 1.0f));

    // Base obsidian material color + sharp glowing energy veins
    float br, bg, bb_c;
    if (mat == 2) {
        br = 0.055f; bg = 0.060f; bb_c = 0.115f;
        float strip = f_abs(f_mod(hz + 14.0f, 28.0f) - 14.0f);
        if (strip < 0.18f) { br += 1.35f; bg += 0.80f; bb_c += 0.14f; }
    } else if (mat == 3) {
        br = 0.04f; bg = 0.09f; bb_c = 0.17f;
        float vein = f_smoothstep(0.93f, 0.995f, f_sin(hy * 3.8f + g_time * 2.5f));
        br += vein * 0.10f; bg += vein * 0.95f; bb_c += vein * 1.25f;
    } else {
        float strata = f_sin(hy * 2.4f + hz * 0.14f);
        br = 0.032f + 0.015f * strata;
        bg = 0.036f + 0.015f * strata;
        bb_c = 0.075f + 0.028f * strata;
        float vein_c = f_smoothstep(0.955f, 0.996f, f_sin(hy * 2.2f + f_sin(hz * 0.2f) * 2.0f));
        float vein_a = f_smoothstep(0.960f, 0.996f, f_sin(hz * 0.35f - hy * 0.8f));
        br += vein_a * 0.95f; bg += vein_c * 0.72f + vein_a * 0.35f; bb_c += vein_c * 1.05f;
    }

    float r = br * (0.18f + diff * 1.15f) + spec * 0.65f + fres * 0.12f;
    float g = bg * (0.20f + diff * 0.90f) + spec * 0.38f + fres * 0.18f;
    float b = bb_c * (0.26f + diff * 0.85f) + spec * 0.45f + fres * 0.32f;

    // Dynamic Point-Light Explosions illuminating canyon walls!
    for (int32_t i = 0; i < vis_ex_n; i++) {
        int32_t idx = vis_ex[i];
        float ldx = ex_x[idx] - hx, ldy = ex_y[idx] - hy, ldz = ex_z[idx] - hz;
        float d2 = ldx * ldx + ldy * ldy + ldz * ldz + 0.9f;
        if (d2 < 75.0f) {
            float life_f = (float)ex_life[idx] / (float)ex_max_life[idx];
            float fade = 1.0f - d2 / 75.0f;
            float att = ((life_f * 10.0f) / d2) * fade * fade;
            if (ex_kind[idx]) { r += att * 0.18f; g += att * 0.85f; b += att * 1.05f; }
            else              { r += att * 1.35f; g += att * 0.50f; b += att * 0.10f; }
        }
    }

    // Distance Beer-Lambert rational fog into dusk horizon
    float fog = 1.0f / (1.0f + t_dist * t_dist * 0.00065f);
    float fr, fg, fb_c;
    shade_sky(rdx, f_max(0.0f, rdy), rdz, &fr, &fg, &fb_c);
    *rr = r * fog + fr * (1.0f - fog);
    *gg = g * fog + fg * (1.0f - fog);
    *bb = b * fog + fb_c * (1.0f - fog);
}

// Volumetric additive entity glow + crisp ray-sphere/torus hits along a ray
static void accumulate_entities(float ox, float oy, float oz, float dx, float dy, float dz, float max_t,
                                float *gr, float *gg, float *gb) {
    float r = 0.0f, g = 0.0f, b = 0.0f;

    // Chrono-Gates (golden glowing 3D torus rings!)
    for (int32_t i = 0; i < vis_gt_n; i++) {
        int32_t idx = vis_gt[i];
        float ez = gt_z[idx] - oz;
        float t = ez / f_max(0.05f, dz);
        if (t > 0.0f && t < max_t) {
            float px = ox + dx * t - gt_x[idx];
            float py = oy + dy * t - gt_y[idx];
            float ring_d = f_abs(f_sqrt(px * px + py * py) - gt_r[idx]);
            if (ring_d < 0.72f) {
                float fade = 1.0f - ring_d / 0.72f;
                fade = fade * fade;
                float glow = (1.0f / (1.0f + ring_d * ring_d * 24.0f)) * fade;
                float core = (ring_d < 0.16f) ? 1.6f : 0.0f;
                float spin = 0.75f + 0.25f * f_sin(gt_rot[idx] * 3.0f + px * 2.0f);
                r += (glow * 0.95f + core) * spin;
                g += (glow * 0.68f + core * 0.85f) * spin;
                b += (glow * 0.12f + core * 0.20f) * spin;
            }
        }
    }

    // Sentinel Drones & Rift Titan Core
    for (int32_t i = 0; i < vis_dr_n; i++) {
        int32_t idx = vis_dr[i];
        float vx = dr_x[idx] - ox, vy = dr_y[idx] - oy, vz = dr_z[idx] - oz;
        float proj = vx * dx + vy * dy + vz * dz;
        if (proj > 0.0f && proj < max_t) {
            float d2 = vx * vx + vy * vy + vz * vz - proj * proj;
            float rad = (dr_kind[idx] == DRONE_TITAN) ? 1.85f : 0.80f;
            float max_d2 = rad * rad * 2.4f;
            if (d2 < max_d2) {
                float fade = 1.0f - d2 / max_d2;
                float glow = (0.18f / (0.10f + d2)) * fade * fade;
                if (dr_flash[idx] > 0) { r += glow * 2.0f; g += glow * 2.0f; b += glow * 2.0f; }
                else if (dr_kind[idx] == DRONE_TITAN) {
                    float core = (d2 < rad * rad * 0.55f) ? 1.6f : 0.0f;
                    r += glow * 1.45f + core * 1.15f;
                    g += glow * 0.22f + core * 0.22f;
                    b += glow * 0.45f + core * 0.42f;
                } else if (dr_kind[idx] == DRONE_PRISM) {
                    float core = (d2 < rad * rad * 0.45f) ? 1.15f : 0.0f;
                    r += glow * 0.65f + core * 0.8f;
                    g += glow * 0.18f + core * 0.30f;
                    b += glow * 1.35f + core * 1.25f;
                } else {
                    float core = (d2 < rad * rad * 0.45f) ? 1.25f : 0.0f;
                    r += glow * 1.35f + core * 1.35f;
                    g += glow * 0.18f + core * 0.30f;
                    b += glow * 0.20f + core * 0.22f;
                }
            }
        }
    }

    // Player Twin Plasma Bolts (bright cyan-white streaks)
    for (int32_t i = 0; i < vis_bl_n; i++) {
        int32_t idx = vis_bl[i];
        float vx = bl_x[idx] - ox, vy = bl_y[idx] - oy, vz = bl_z[idx] - oz;
        float proj = vx * dx + vy * dy + vz * dz;
        if (proj > 0.0f && proj < max_t) {
            float d2 = vx * vx + vy * vy + vz * vz - proj * proj;
            if (d2 < 0.75f) {
                float fade = 1.0f - d2 / 0.75f;
                float glow = (0.06f / (0.03f + d2)) * fade * fade;
                r += glow * 0.30f; g += glow * 1.25f; b += glow * 1.65f;
            }
        }
    }

    // Enemy Plasma Orbs (crimson-magenta)
    for (int32_t i = 0; i < vis_eb_n; i++) {
        int32_t idx = vis_eb[i];
        float vx = eb_x[idx] - ox, vy = eb_y[idx] - oy, vz = eb_z[idx] - oz;
        float proj = vx * dx + vy * dy + vz * dz;
        if (proj > 0.0f && proj < max_t) {
            float d2 = vx * vx + vy * vy + vz * vz - proj * proj;
            if (d2 < 0.95f) {
                float fade = 1.0f - d2 / 0.95f;
                float glow = (0.09f / (0.035f + d2)) * fade * fade;
                r += glow * 1.55f; g += glow * 0.20f; b += glow * 0.65f;
            }
        }
    }

    // Explosions (dynamic glowing plasma spheres!)
    for (int32_t i = 0; i < vis_ex_n; i++) {
        int32_t idx = vis_ex[i];
        float vx = ex_x[idx] - ox, vy = ex_y[idx] - oy, vz = ex_z[idx] - oz;
        float proj = vx * dx + vy * dy + vz * dz;
        if (proj > 0.0f && proj < max_t) {
            float d2 = vx * vx + vy * vy + vz * vz - proj * proj;
            float prog = 1.0f - (float)ex_life[idx] / (float)ex_max_life[idx];
            float rad = ex_r[idx] * (0.25f + prog * 0.85f);
            if (d2 < rad * rad) {
                float lf = (1.0f - prog);
                float fall = 1.0f - d2 / (rad * rad);
                float core = fall * fall * lf * 1.65f;
                if (ex_kind[idx]) { r += core * 0.25f; g += core * 1.05f; b += core * 1.20f; }
                else              { r += core * 1.75f; g += core * 0.72f; b += core * 0.15f; }
            }
        }
    }

    *gr = r; *gg = g; *gb = b;
}

static uint32_t trace_pixel(float rdx, float rdy, float rdz, int32_t steps, int32_t do_ultra, float dither) {
    float r = 0.0f, g = 0.0f, b = 0.0f;

    // 1. Check analytical obsidian sea plane intersection (y = SEA_Y)
    float t_sea = 1000.0f;
    if (rdy < -0.002f) {
        t_sea = (SEA_Y - g_cam_y) / rdy;
        if (t_sea < 0.0f || t_sea > 72.0f) t_sea = 1000.0f;
    }

    // 2. Check Player Ship tight bounding sphere early-out
    float svx = p_x - g_cam_x, svy = p_y - g_cam_y, svz = p_z - g_cam_z;
    float s_proj = svx * rdx + svy * rdy + svz * rdz;
    float s_d2 = svx * svx + svy * svy + svz * svz - s_proj * s_proj;
    int32_t check_ship = (s_proj > 0.0f && s_d2 < 3.40f);
    float t_ship = 1000.0f;
    if (check_ship) {
        float t = f_max(0.5f, s_proj - 1.65f);
        for (int32_t i = 0; i < 20; i++) {
            float d = map_ship(g_cam_x + rdx * t, g_cam_y + rdy * t, g_cam_z + rdz * t);
            if (d < 0.015f) { t_ship = t; break; }
            t += d;
            if (t > s_proj + 1.85f) break;
        }
    }

    // 3. Raymarch Canyon SDF up to min(t_sea, t_ship, 68.0)
    float max_march = f_min(68.0f, f_min(t_sea, t_ship));
    float t = 0.1f + dither * 0.15f;
    int32_t hit_mat = 0;
    float t_hit = 1000.0f;
    for (int32_t i = 0; i < steps; i++) {
        float px = g_cam_x + rdx * t;
        float py = g_cam_y + rdy * t;
        float pz = g_cam_z + rdz * t;
        int32_t mat;
        float d = map_canyon(px, py, pz, &mat);
        if (d < 0.025f * (1.0f + t * 0.03f)) { hit_mat = mat; t_hit = t; break; }
        t += d * 0.92f;
        if (t >= max_march) break;
    }

    float max_ent_t = f_min(t_hit, f_min(t_sea, t_ship));

    if (t_ship < t_hit && t_ship < t_sea) {
        // Shade Player Interceptor! (sleek dark obsidian-titanium hull + cyan trim)
        float hx = g_cam_x + rdx * t_ship, hy = g_cam_y + rdy * t_ship, hz = g_cam_z + rdz * t_ship;
        float nx, ny, nz;
        eval_ship_normal(hx, hy, hz, &nx, &ny, &nz);
        float diff = f_max(0.0f, nx * g_sun_x + ny * g_sun_y + nz * g_sun_z);
        float fres = f_pow4(1.0f - f_clamp(-(nx * rdx + ny * rdy + nz * rdz), 0.0f, 1.0f));
        r = 0.06f + diff * 0.32f + fres * (boosting ? 1.25f : 0.18f);
        g = 0.08f + diff * 0.35f + fres * (boosting ? 0.82f : 0.75f);
        b = 0.14f + diff * 0.44f + fres * (boosting ? 0.20f : 1.15f);
        // Glowing wingtip strips
        if (f_abs(hx - p_x) > 1.05f) { r += 0.15f; g += 0.85f; b += 1.25f; }
        // Cockpit canopy highlight
        if (ny > 0.32f && f_abs(hx - p_x) < 0.24f && hz > p_z - 0.1f) {
            r += 0.18f; g += 0.72f; b += 1.10f;
        }
        if (hit_flash > 0) { r += 0.9f; g += 0.15f; b += 0.15f; }
    } else if (t_sea < t_hit) {
        // Liquid-Obsidian Reflective Sea
        float hx = g_cam_x + rdx * t_sea, hz = g_cam_z + rdz * t_sea;
        float w1 = f_cos(hx * 1.45f + g_time * 2.2f) * 0.06f;
        float w2 = f_cos(hz * 1.15f - g_time * 4.5f) * 0.055f;
        float nx = -w1, ny = 1.0f, nz = -w2;
        float inv = 1.0f / f_sqrt(nx * nx + ny * ny + nz * nz);
        nx *= inv; ny *= inv; nz *= inv;
        float dot_rn = rdx * nx + rdy * ny + rdz * nz;
        float rx = rdx - 2.0f * dot_rn * nx;
        float ry = f_abs(rdy - 2.0f * dot_rn * ny);
        float rz = rdz - 2.0f * dot_rn * nz;
        float fres = 0.22f + 0.78f * f_pow4(1.0f - f_clamp(-dot_rn, 0.0f, 1.0f));

        float rr = 0.0f, rg = 0.0f, rb = 0.0f;
        if (do_ultra) {
            // ULTRA SWEAT MODE: True secondary 16-step raymarched reflection bounce!
            float rt = 0.22f;
            int32_t rmat = 0;
            for (int32_t i = 0; i < 16; i++) {
                float d = map_canyon(hx + rx * rt, SEA_Y + 0.05f + ry * rt, hz + rz * rt, &rmat);
                if (d < 0.07f) break;
                rt += d * 0.98f;
                if (rt > 42.0f) { rmat = 0; break; }
            }
            if (rmat > 0) {
                shade_canyon_hit(hx + rx * rt, SEA_Y + 0.05f + ry * rt, hz + rz * rt, rx, ry, rz, rmat, rt, 0, &rr, &rg, &rb);
            } else {
                shade_sky(rx, ry, rz, &rr, &rg, &rb);
            }
        } else {
            shade_sky(rx, ry, rz, &rr, &rg, &rb);
        }

        // Reflect glowing entities off sea!
        float er, eg, eb;
        accumulate_entities(hx, SEA_Y + 0.04f, hz, rx, ry, rz, 46.0f, &er, &eg, &eb);
        rr += er * 0.72f; rg += eg * 0.72f; rb += eb * 0.72f;

        // Subtle cyan synthwave grid lines on the obsidian sea
        float gx = f_abs(f_mod(hx - canyon_cx(hz), 1.6f) - 0.8f);
        float gz = f_abs(f_mod(hz, 2.2f) - 1.1f);
        float grid = (gx > 0.74f || gz > 1.04f) ? 0.22f : 0.0f;

        float fog = 1.0f / (1.0f + t_sea * t_sea * 0.00058f);
        float fr, fg, fb_c;
        shade_sky(rdx, f_max(0.0f, rdy), rdz, &fr, &fg, &fb_c);
        r = (0.02f + rr * fres) * fog + fr * (1.0f - fog);
        g = (0.03f + rg * fres + grid * 0.7f) * fog + fg * (1.0f - fog);
        b = (0.06f + rb * fres + grid * 1.1f) * fog + fb_c * (1.0f - fog);
    } else if (hit_mat > 0) {
        shade_canyon_hit(g_cam_x + rdx * t_hit, g_cam_y + rdy * t_hit, g_cam_z + rdz * t_hit,
                         rdx, rdy, rdz, hit_mat, t_hit, do_ultra, &r, &g, &b);
    } else {
        shade_sky(rdx, rdy, rdz, &r, &g, &b);
    }

    // 4. Twin Ion Thruster Glow (smooth falloff, zero hard circle cutoff!)
    for (int32_t side = -1; side <= 1; side += 2) {
        float ex = p_x + (float)side * 0.30f * s_cr;
        float ey = p_y + (float)side * 0.30f * s_sr;
        float ez = p_z - 0.92f;
        float vx = ex - g_cam_x, vy = ey - g_cam_y, vz = ez - g_cam_z;
        float proj = vx * rdx + vy * rdy + vz * rdz;
        if (proj > 0.0f && proj < max_ent_t + 0.5f) {
            float d2 = vx * vx + vy * vy + vz * vz - proj * proj;
            if (d2 < 0.26f) {
                float fade = 1.0f - d2 / 0.26f;
                float pulse = 0.85f + 0.25f * f_sin(g_time * 38.0f + (float)side);
                float thr = ((0.032f * pulse) / (0.014f + d2)) * fade * fade;
                if (boosting) { r += thr * 1.45f; g += thr * 0.92f; b += thr * 0.18f; }
                else          { r += thr * 0.18f; g += thr * 0.92f; b += thr * 1.45f; }
            }
        }
    }

    // 5. Additive Volumetric Entity Glow (gates, drones, bolts, explosions)
    float gr, gg, gb;
    accumulate_entities(g_cam_x, g_cam_y, g_cam_z, rdx, rdy, rdz, max_ent_t, &gr, &gg, &gb);
    r += gr; g += gg; b += gb;

    // Gate / Hit screen flashes
    if (gate_flash > 0) { float gf = (float)gate_flash * 0.025f; r += gf; g += gf * 0.8f; b += gf * 0.2f; }
    if (hit_flash > 0)  { float hf = (float)hit_flash * 0.032f; r += hf; }

    // 6. ACES Filmic Tone Mapping + Rich Contrast Curve + Bayer Dither
    r = f_clamp((r * (2.51f * r + 0.03f)) / (r * (2.43f * r + 0.59f) + 0.14f), 0.0f, 1.0f);
    g = f_clamp((g * (2.51f * g + 0.03f)) / (g * (2.43f * g + 0.59f) + 0.14f), 0.0f, 1.0f);
    b = f_clamp((b * (2.51f * b + 0.03f)) / (b * (2.43f * b + 0.59f) + 0.14f), 0.0f, 1.0f);
    // Crisp contrast blend between linear and sqrt gamma (prevents washed-out darks!)
    r = r * 0.45f + f_sqrt(r) * 0.55f;
    g = g * 0.45f + f_sqrt(g) * 0.55f;
    b = b * 0.45f + f_sqrt(b) * 0.55f;

    float dth = (dither - 0.5f) * (1.5f / 255.0f);
    uint32_t ir = (uint32_t)f_clamp((r + dth) * 255.0f, 0.0f, 255.0f);
    uint32_t ig = (uint32_t)f_clamp((g + dth) * 255.0f, 0.0f, 255.0f);
    uint32_t ib = (uint32_t)f_clamp((b + dth) * 255.0f, 0.0f, 255.0f);
    return 0xFF000000u | (ib << 16) | (ig << 8) | ir;
}

// ── 2D HUD Overlay Helpers ──────────────────────────────────────────────────
static inline void put_px(int32_t x, int32_t y, uint32_t col) {
    if ((uint32_t)x >= FB_W || (uint32_t)y >= FB_H) return;
    fb[y * FB_W + x] = col;
}
static void fill_rect(int32_t x, int32_t y, int32_t w, int32_t h, uint32_t col) {
    int32_t x0 = i_max(0, x), y0 = i_max(0, y);
    int32_t x1 = i_min(FB_W, x + w), y1 = i_min(FB_H, y + h);
    for (int32_t py = y0; py < y1; py++) {
        uint32_t *row = &fb[py * FB_W];
        for (int32_t px = x0; px < x1; px++) row[px] = col;
    }
}
static void stroke_rect(int32_t x, int32_t y, int32_t w, int32_t h, uint32_t col) {
    fill_rect(x, y, w, 1, col);
    fill_rect(x, y + h - 1, w, 1, col);
    fill_rect(x, y, 1, h, col);
    fill_rect(x + w - 1, y, 1, h, col);
}
static void draw_text(int32_t x, int32_t y, const char *s, int32_t scale, uint32_t col) {
    int32_t cx = x;
    for (int32_t i = 0; s[i] != '\0'; i++) {
        uint8_t ch = (uint8_t)s[i];
        if (ch >= 32 && ch <= 126) {
            const uint8_t *g = FONT_5X7[ch - 32];
            for (int32_t r = 0; r < 7; r++) {
                uint8_t row = g[r];
                for (int32_t c = 0; c < 5; c++) {
                    if (row & (16 >> c)) {
                        if (scale == 1) put_px(cx + c, y + r, col);
                        else fill_rect(cx + c * scale, y + r * scale, scale, scale, col);
                    }
                }
            }
        }
        cx += 6 * scale;
    }
}
static void draw_int(int32_t x, int32_t y, int32_t v, int32_t scale, uint32_t col) {
    char tmp[16], buf[16];
    int32_t n = 0, i = 0;
    if (v < 0) { buf[i++] = '-'; v = -v; }
    if (v == 0) { buf[i++] = '0'; buf[i] = '\0'; draw_text(x, y, buf, scale, col); return; }
    while (v > 0) { tmp[n++] = (char)('0' + (v % 10)); v /= 10; }
    while (n > 0) buf[i++] = tmp[--n];
    buf[i] = '\0';
    draw_text(x, y, buf, scale, col);
}

static void render_frame(void) {
    frame_count++;
    g_time = (float)tick_count * (1.0f / 60.0f);
    g_fov_scale = boosting ? 1.18f : 0.94f;

    float shx = shake > 0.0f ? f_sin(g_time * 53.0f) * shake * 0.14f : 0.0f;
    float shy = shake > 0.0f ? f_cos(g_time * 61.0f) * shake * 0.14f : 0.0f;
    g_cam_x = cam_x + shx;
    g_cam_y = cam_y + shy;
    g_cam_z = cam_z;

    // Camera looks ahead down the canyon curve
    float look_x = p_x * 0.5f + canyon_cx(p_z + 10.0f) * 0.5f;
    float look_y = p_y * 0.45f + 0.15f;
    float look_z = p_z + 10.0f;
    float fx = look_x - g_cam_x, fy = look_y - g_cam_y, fz = look_z - g_cam_z;
    float fl = 1.0f / f_max(1e-5f, f_sqrt(fx * fx + fy * fy + fz * fz));
    c_fwd_x = fx * fl; c_fwd_y = fy * fl; c_fwd_z = fz * fl;
    // Right = normalize(cross(up(0,1,0), fwd))
    float rx = c_fwd_z, ry = 0.0f, rz = -c_fwd_x;
    float rl = 1.0f / f_max(1e-5f, f_sqrt(rx * rx + rz * rz));
    c_rt_x = rx * rl; c_rt_y = ry; c_rt_z = rz * rl;
    // Bank camera slightly with ship roll!
    float cr = f_cos(p_roll * 0.25f), sr = f_sin(p_roll * 0.25f);
    float ux = c_fwd_y * c_rt_z - c_fwd_z * c_rt_y;
    float uy = c_fwd_z * c_rt_x - c_fwd_x * c_rt_z;
    float uz = c_fwd_x * c_rt_y - c_fwd_y * c_rt_x;
    float nrx = c_rt_x * cr + ux * sr, nry = c_rt_y * cr + uy * sr, nrz = c_rt_z * cr + uz * sr;
    c_up_x = ux * cr - c_rt_x * sr; c_up_y = uy * cr - c_rt_y * sr; c_up_z = uz * cr - c_rt_z * sr;
    c_rt_x = nrx; c_rt_y = nry; c_rt_z = nrz;

    // Ship trig for SDF rotation
    s_cr = f_cos(p_roll); s_sr = f_sin(p_roll);
    s_cp = f_cos(p_pitch); s_sp = f_sin(p_pitch);

    // Sun direction slightly off-center ahead
    g_sun_x = 0.14f; g_sun_y = 0.20f; g_sun_z = 0.969f;

    // Cull entities in front of camera
    vis_gt_n = 0;
    for (int32_t i = 0; i < MAX_GATES; i++) if (gt_alive[i] && gt_z[i] > g_cam_z && gt_z[i] < g_cam_z + 75.0f) vis_gt[vis_gt_n++] = i;
    vis_dr_n = 0;
    for (int32_t i = 0; i < MAX_DRONES; i++) if (dr_alive[i] && dr_z[i] > g_cam_z && dr_z[i] < g_cam_z + 75.0f) vis_dr[vis_dr_n++] = i;
    vis_bl_n = 0;
    for (int32_t i = 0; i < MAX_BOLTS; i++) if (bl_alive[i] && bl_z[i] > g_cam_z && bl_z[i] < g_cam_z + 70.0f) vis_bl[vis_bl_n++] = i;
    vis_eb_n = 0;
    for (int32_t i = 0; i < MAX_EBOLTS; i++) if (eb_alive[i] && eb_z[i] > g_cam_z && eb_z[i] < g_cam_z + 70.0f) vis_eb[vis_eb_n++] = i;
    vis_ex_n = 0;
    for (int32_t i = 0; i < MAX_EXP; i++) if (ex_alive[i] && ex_z[i] > g_cam_z - 2.0f && ex_z[i] < g_cam_z + 75.0f) vis_ex[vis_ex_n++] = i;

    int32_t scale = (quality == 1) ? 2 : 1;
    int32_t steps = (quality == 1) ? 20 : ((quality == 2) ? 28 : 42);
    int32_t do_ultra = (quality == 3) ? 1 : 0;
    float aspect = (float)FB_W / (float)FB_H;

    for (int32_t y = 0; y < FB_H; y += scale) {
        float ny = (1.0f - 2.0f * ((float)y + 0.5f * (float)scale) / (float)FB_H) * g_fov_scale;
        for (int32_t x = 0; x < FB_W; x += scale) {
            float nx = (2.0f * ((float)x + 0.5f * (float)scale) / (float)FB_W - 1.0f) * aspect * g_fov_scale;
            float rdx = c_fwd_x + c_rt_x * nx + c_up_x * ny;
            float rdy = c_fwd_y + c_rt_y * nx + c_up_y * ny;
            float rdz = c_fwd_z + c_rt_z * nx + c_up_z * ny;
            float inv = 1.0f / f_sqrt(rdx * rdx + rdy * rdy + rdz * rdz);
            float dth = BAYER4[((y & 3) << 2) | (x & 3)];
            uint32_t col = trace_pixel(rdx * inv, rdy * inv, rdz * inv, steps, do_ultra, dth);
            if (scale == 1) {
                fb[y * FB_W + x] = col;
            } else {
                int32_t i0 = y * FB_W + x;
                fb[i0] = col;
                fb[i0 + 1] = col;
                fb[i0 + FB_W] = col;
                fb[i0 + FB_W + 1] = col;
            }
        }
    }

    // ── Crisp 5x7 Bitmap HUD Overlay ────────────────────────────────────────
    draw_text(10, 8, "SCORE", 1, rgba(148, 163, 184, 255));
    draw_int(10, 18, score, 2, rgba(251, 191, 36, 255));

    if (combo > 1) {
        draw_text(108, 18, "X", 2, rgba(251, 191, 36, 255));
        draw_int(120, 18, combo, 2, rgba(255, 255, 255, 255));
    }

    int32_t dist_m = (int32_t)(p_z * 2.5f);
    draw_text(196, 8, "DIST", 1, rgba(148, 163, 184, 255));
    draw_int(196, 18, dist_m, 1, rgba(226, 232, 240, 255));
    draw_text(250, 18, "M", 1, rgba(148, 163, 184, 255));

    draw_text(276, 8, "MACH", 1, rgba(148, 163, 184, 255));
    draw_int(276, 18, (int32_t)(p_spd * 340.0f), 1, boosting ? rgba(251, 191, 36, 255) : rgba(56, 189, 248, 255));

    // Edition & Quality badges (top-right)
    const char *qstr = (quality == 1) ? "Q:FAST" : ((quality == 2) ? "Q:HIGH" : "Q:ULTRA");
    uint32_t qcol = (quality == 3) ? rgba(244, 63, 94, 255) : rgba(56, 189, 248, 255);
    fill_rect(346, 6, 56, 14, rgba(14, 20, 34, 255));
    stroke_rect(346, 6, 56, 14, qcol);
    draw_text(353, 10, qstr, 1, qcol);

    fill_rect(406, 6, 66, 14, rgba(14, 24, 42, 255));
    stroke_rect(406, 6, 66, 14, rgba(56, 189, 248, 255));
    draw_text(426, 10, "CGIG", 1, rgba(56, 189, 248, 255));

    // Boss HP Bar
    if (boss_active_idx >= 0 && dr_alive[boss_active_idx]) {
        draw_text(184, 34, "RIFT TITAN CORE", 1, rgba(244, 63, 94, 255));
        fill_rect(140, 44, 200, 6, rgba(20, 12, 22, 255));
        int32_t bw = (dr_hp[boss_active_idx] * 198) / i_max(1, dr_max_hp[boss_active_idx]);
        fill_rect(141, 45, bw, 4, rgba(244, 63, 94, 255));
        stroke_rect(140, 44, 200, 6, rgba(251, 113, 133, 255));
    }

    // Center subtle crosshair
    int32_t mx = FB_W / 2, my = FB_H / 2;
    put_px(mx - 6, my, rgba(103, 232, 249, 255)); put_px(mx - 5, my, rgba(103, 232, 249, 255));
    put_px(mx + 5, my, rgba(103, 232, 249, 255)); put_px(mx + 6, my, rgba(103, 232, 249, 255));
    put_px(mx, my - 6, rgba(103, 232, 249, 255)); put_px(mx, my + 6, rgba(103, 232, 249, 255));

    // Bottom Hull & Overdrive bars
    draw_text(10, FB_H - 22, "HULL", 1, rgba(148, 163, 184, 255));
    fill_rect(42, FB_H - 22, 102, 8, rgba(16, 22, 34, 255));
    fill_rect(43, FB_H - 21, (hull * 100) / max_hull, 6, hull > 35 ? rgba(52, 211, 153, 255) : rgba(244, 63, 94, 255));
    stroke_rect(42, FB_H - 22, 102, 8, rgba(71, 85, 105, 255));

    draw_text(162, FB_H - 22, "BOOST", 1, rgba(148, 163, 184, 255));
    fill_rect(198, FB_H - 22, 102, 8, rgba(16, 22, 34, 255));
    fill_rect(199, FB_H - 21, (int32_t)overdrive, 6, boosting ? rgba(251, 191, 36, 255) : rgba(56, 189, 248, 255));
    stroke_rect(198, FB_H - 22, 102, 8, rgba(71, 85, 105, 255));

    draw_text(318, FB_H - 22, "WASD/SPC/SHFT/Q", 1, rgba(148, 163, 184, 255));

    if (game_over) {
        fill_rect(116, 98, 248, 72, rgba(12, 16, 28, 255));
        stroke_rect(116, 98, 248, 72, rgba(244, 63, 94, 255));
        draw_text(154, 112, "HULL BREACHED", 2, rgba(244, 63, 94, 255));
        draw_text(156, 140, "SCORE:", 1, rgba(148, 163, 184, 255));
        draw_int(198, 140, score, 1, rgba(251, 191, 36, 255));
        draw_text(254, 140, "[R] RETRY", 1, rgba(56, 189, 248, 255));
    }
}

// ── Hashes & Benchmarks ─────────────────────────────────────────────────────
static uint32_t compute_state_hash(void) {
    uint32_t h = 0x811c9dc5u;
    h = fnv_u32(h, tick_count);
    h = fnv_u32(h, (uint32_t)score);
    h = fnv_u32(h, (uint32_t)combo);
    h = fnv_u32(h, (uint32_t)hull);
    h = fnv_u32(h, f32_bits(p_x));
    h = fnv_u32(h, f32_bits(p_y));
    h = fnv_u32(h, f32_bits(p_z));
    for (int32_t i = 0; i < MAX_DRONES; i++) {
        if (!dr_alive[i]) continue;
        h = fnv_u32(h, (uint32_t)dr_hp[i]);
        h = fnv_u32(h, f32_bits(dr_x[i]));
        h = fnv_u32(h, f32_bits(dr_z[i]));
    }
    return h;
}
static uint32_t compute_fb_hash(void) {
    uint32_t h = 0x811c9dc5u;
    for (int32_t i = 0; i < FB_PIXELS; i += 16) h = fnv_u32(h, fb[i]);
    return h;
}

// ── Public WASM ABI ─────────────────────────────────────────────────────────
WASM_EXPORT("init")
void game_init(uint32_t seed) {
    rng_state = seed ? seed : 0x501A415Fu;
    tick_count = 0; frame_count = 0; sound_count = 0;
    quality = 2; paused = 0; game_over = 0;
    score = 0; combo = 1; combo_timer = 0; sector = 1;
    next_boss_dist = 1500; hull = 100; max_hull = 100;
    overdrive = 60.0f; boosting = 0; fire_cd = 0; fire_side = 0;
    hit_flash = 0; gate_flash = 0; shake = 0.0f;
    mouse_down_l = 0; mouse_down_r = 0; mouse_active = 0;
    p_x = canyon_cx(0.0f); p_y = -0.2f; p_z = 0.0f;
    p_vx = 0.0f; p_vy = 0.0f; p_spd = 0.46f;
    p_roll = 0.0f; p_pitch = 0.0f;
    cam_x = p_x; cam_y = p_y + 0.95f; cam_z = -3.25f;
    boss_active_idx = -1;
    for (int32_t i = 0; i < MAX_GATES; i++) gt_alive[i] = 0;
    for (int32_t i = 0; i < MAX_DRONES; i++) dr_alive[i] = 0;
    for (int32_t i = 0; i < MAX_BOLTS; i++) bl_alive[i] = 0;
    for (int32_t i = 0; i < MAX_EBOLTS; i++) eb_alive[i] = 0;
    for (int32_t i = 0; i < MAX_EXP; i++) ex_alive[i] = 0;
    next_gate_z = 18.0f; next_drone_z = 24.0f;
    spawn_gate_at(16.0f);
    spawn_gate_at(38.0f);
    spawn_drone_at(22.0f, DRONE_SCOUT);
    spawn_drone_at(30.0f, DRONE_PRISM);
    last_sim_hash = compute_state_hash();
}

WASM_EXPORT("step")
void game_step(uint32_t ticks, uint32_t input_mask) {
    sound_count = 0;
    if (paused && ticks == 0) return;
    uint32_t n = ticks == 0 ? 1u : ticks;
    for (uint32_t i = 0; i < n; i++) sim_step_once(input_mask);
    last_sim_hash = compute_state_hash();
}

WASM_EXPORT("render")
void game_render(void) {
    render_frame();
    last_fb_hash = compute_fb_hash();
}

WASM_EXPORT("set_quality")
void game_set_quality(int32_t q) {
    if (q < 1) q = 1;
    if (q > 3) q = 3;
    quality = q;
}

WASM_EXPORT("on_key_down")
void game_on_key_down(int32_t k) {
    if (k == 'Q' || k == 'q') { quality = (quality % 3) + 1; push_sound(SFX_QUAL, 380 + quality * 120, 40, 0); }
    else if (k == 'P' || k == 'p') paused = !paused;
    else if (k == 'R' || k == 'r') game_init(rng_state ^ 0x9E3779B9u);
}

WASM_EXPORT("on_mouse_move")
void game_on_mouse_move(int32_t x, int32_t y) {
    if (x < 0 || y < 0 || x >= FB_W || y >= FB_H) { mouse_active = 0; return; }
    if (mouse_down_l || mouse_down_r) {
        mouse_active = 1;
        float cx = canyon_cx(p_z);
        mouse_tx = cx + ((float)x / (float)FB_W - 0.5f) * 7.6f;
        mouse_ty = 1.6f - ((float)y / (float)FB_H) * 3.4f;
    }
}
WASM_EXPORT("on_mouse_down")
void game_on_mouse_down(int32_t x, int32_t y, int32_t btn) {
    if (btn == 0) mouse_down_l = 1;
    if (btn == 2) mouse_down_r = 1;
    game_on_mouse_move(x, y);
}
WASM_EXPORT("on_mouse_up")
void game_on_mouse_up(int32_t btn) {
    if (btn == 0) mouse_down_l = 0;
    if (btn == 2) mouse_down_r = 0;
    if (!mouse_down_l && !mouse_down_r) mouse_active = 0;
}

WASM_EXPORT("fb_ptr")    uint32_t game_fb_ptr(void)    { return (uint32_t)(uintptr_t)fb; }
WASM_EXPORT("fb_width")  uint32_t game_fb_width(void)  { return FB_W; }
WASM_EXPORT("fb_height") uint32_t game_fb_height(void) { return FB_H; }
WASM_EXPORT("sound_ptr") uint32_t game_sound_ptr(void) { return (uint32_t)(uintptr_t)sounds; }

WASM_EXPORT("get_stat")
int32_t game_get_stat(int32_t id) {
    if (id == 0) return score;
    if (id == 1) return combo;
    if (id == 2) return (int32_t)(p_z * 2.5f);
    if (id == 3) return hull;
    if (id == 4) return (int32_t)overdrive;
    if (id == 5) return sector;
    if (id == 6) return game_over;
    if (id == 7) return paused;
    if (id == 8) return quality;
    if (id == 9) return sound_count;
    if (id == 10) return (int32_t)last_sim_hash;
    if (id == 11) return (int32_t)last_fb_hash;
    if (id == 12) return (boss_active_idx >= 0 && dr_alive[boss_active_idx]) ? dr_hp[boss_active_idx] : 0;
    return 0;
}

static void setup_bench_scene(void) {
    game_init(0xC0DEC0DEu);
    p_z = 85.0f;
    p_x = canyon_cx(p_z);
    p_y = -0.35f;
    cam_x = p_x; cam_y = p_y + 0.95f; cam_z = p_z - 3.25f;
    for (int32_t i = 0; i < MAX_GATES; i++) gt_alive[i] = 0;
    for (int32_t i = 0; i < MAX_DRONES; i++) dr_alive[i] = 0;
    for (int32_t i = 0; i < MAX_EXP; i++) ex_alive[i] = 0;
    spawn_gate_at(p_z + 12.0f);
    spawn_gate_at(p_z + 30.0f);
    spawn_drone_at(p_z + 19.0f, DRONE_TITAN);
    spawn_drone_at(p_z + 14.0f, DRONE_SCOUT);
    spawn_drone_at(p_z + 16.0f, DRONE_PRISM);
    spawn_explosion(p_x + 2.4f, p_y + 0.4f, p_z + 18.0f, 2.4f, 0);
    spawn_explosion(p_x - 2.1f, p_y + 0.2f, p_z + 13.0f, 1.7f, 1);
    next_gate_z = p_z + 48.0f;
    next_drone_z = p_z + 36.0f;
    boss_active_idx = 0;
    hull = 100;
}

WASM_EXPORT("run_sim_benchmark")
uint32_t game_run_sim_benchmark(uint32_t frames) {
    setup_bench_scene();
    for (uint32_t i = 0; i < frames; i++) {
        sound_count = 0;
        uint32_t mask = 16u | ((i & 32u) ? 1u : 2u);
        sim_step_once(mask);
    }
    last_sim_hash = compute_state_hash();
    return last_sim_hash;
}

WASM_EXPORT("run_render_benchmark")
uint32_t game_run_render_benchmark(uint32_t frames, int32_t q) {
    setup_bench_scene();
    quality = q < 1 ? 1 : (q > 3 ? 3 : q);
    for (uint32_t i = 0; i < frames; i++) {
        sound_count = 0;
        sim_step_once(16u);
        render_frame();
    }
    last_sim_hash = compute_state_hash();
    last_fb_hash = compute_fb_hash();
    return last_sim_hash ^ last_fb_hash;
}
