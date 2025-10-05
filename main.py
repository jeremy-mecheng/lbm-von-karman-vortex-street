import numpy as np
import matplotlib.pyplot as plt

def main():
    # --- Parámetros ---
    Nx, Ny = 400, 100
    Nt = 5000
    tau = 0.53               # puedes probar 0.56 si ves ruido
    omega = 1.0 / tau
    eps = 1e-12

    # --- D2Q9 ---
    ex = np.array([0, 0,  1, 1,  1,  0, -1, -1, -1], dtype=np.float64)
    ey = np.array([0, 1,  1, 0, -1, -1, -1,  0,  1], dtype=np.float64)
    w  = np.array([4/9, 1/9, 1/36, 1/9, 1/36, 1/9, 1/36, 1/9, 1/36], dtype=np.float64)
    opp = np.array([0, 5, 6, 7, 8, 1, 2, 3, 4])

    # --- Obstáculo: cilindro ---
    y, x = np.ogrid[:Ny, :Nx]
    cx, cy, R = Nx // 4, Ny // 2, 13
    cylinder = (x - cx)**2 + (y - cy)**2 < R**2
    fluid = ~cylinder

    # --- Estado inicial: equilibrio con u0 pequeño ---
    rho0 = 1.0
    u0x, u0y = 0.03, 0.0   # Ma ≲ 0.05 -> estable

    ux0 = np.full((Ny, Nx), u0x, dtype=np.float64)
    uy0 = np.full((Ny, Nx), u0y, dtype=np.float64)
    ux0[cylinder] = 0.0
    uy0[cylinder] = 0.0

    def feq(rho, ux, uy):
        eu = ex[None, None, :] * ux[:, :, None] + ey[None, None, :] * uy[:, :, None]
        u2 = ux**2 + uy**2
        return w[None, None, :] * rho[:, :, None] * (1 + 3*eu + 4.5*eu**2 - 1.5*u2[:, :, None])

    F = feq(np.full((Ny, Nx), rho0, dtype=np.float64), ux0, uy0).copy()
    # (opcional) ruido minúsculo manteniendo positividad
    # F += 1e-5 * np.random.randn(Ny, Nx, 9); F = np.maximum(F, 0.0)

    # --- Bucle temporal ---
    for it in range(Nt):
        # Streaming periódico
        for i in range(9):
            F[:, :, i] = np.roll(np.roll(F[:, :, i], int(ex[i]), axis=1), int(ey[i]), axis=0)

        # Bounce-back en sólidos
        bb = F[cylinder, :].copy()
        F[cylinder, :] = bb[:, opp]

        # Macromagnitudes
        rho = F.sum(axis=2)
        rho = np.maximum(rho, eps)
        ux  = (F * ex).sum(axis=2) / rho
        uy  = (F * ey).sum(axis=2) / rho
        ux[cylinder] = 0.0
        uy[cylinder] = 0.0

        # (opcional) tope suave de velocidad por seguridad
        umax = 0.2
        mag = np.sqrt(ux**2 + uy**2)
        mask = mag > umax
        if np.any(mask):
            scale = umax / (mag[mask] + eps)
            ux[mask] *= scale
            uy[mask] *= scale

        # Colisión (solo fluido)
        Feq = feq(rho, ux, uy)
        F[fluid, :] += -omega * (F[fluid, :] - Feq[fluid, :])

        if not np.isfinite(F).all():
            print(f"[WARN] Valores no finitos en iter {it}. Reduce u0x o sube tau.")
            break

    # --- Postproceso final ---
    rho = F.sum(axis=2); rho = np.maximum(rho, eps)
    ux  = (F * ex).sum(axis=2) / rho
    uy  = (F * ey).sum(axis=2) / rho
    ux[cylinder] = 0.0; uy[cylinder] = 0.0
    speed = np.sqrt(ux**2 + uy**2)

    print("Resumen final:")
    print(f"  rho:  min={rho.min():.6f}, max={rho.max():.6f}")
    print(f"  ux:   min={ux.min():.6f},  max={ux.max():.6f}")
    print(f"  uy:   min={uy.min():.6f},  max={uy.max():.6f}")
    print(f"  |u|:  min={speed.min():.6f}, max={speed.max():.6f}")

    # Guardar arrays
    np.save("ux_final.npy", ux)
    np.save("uy_final.npy", uy)
    np.save("speed_final.npy", speed)

    # --- SUBPLOTS combinados: magnitud y streamlines ---
    speed_masked = np.ma.array(speed, mask=cylinder)
    vmin, vmax = 0.0, float(np.nanmax(speed[fluid]))

    fig, axs = plt.subplots(1, 2, figsize=(14, 4), constrained_layout=True)

    # (A) Magnitud de velocidad
    im0 = axs[0].imshow(speed_masked, origin='lower', interpolation='nearest',
                        vmin=vmin, vmax=vmax)
    axs[0].set_title('Magnitud de velocidad (final)')
    axs[0].set_xlabel('x'); axs[0].set_ylabel('y')

    # (B) Streamlines sobre el mismo campo
    axs[1].imshow(speed_masked, origin='lower', interpolation='bilinear',
                  vmin=vmin, vmax=vmax, alpha=0.4)
    X, Y = np.meshgrid(np.arange(Nx), np.arange(Ny))
    U = ux.copy(); V = uy.copy()
    # evita flechas dentro del cilindro
    U[cylinder] = np.nan; V[cylinder] = np.nan
    axs[1].streamplot(X, Y, U, V, density=1.2, linewidth=0.7, arrowsize=0.9)
    axs[1].set_title('Streamlines (final)')
    axs[1].set_xlabel('x'); axs[1].set_ylabel('y')

    # Colorbar compartida
    cbar = fig.colorbar(im0, ax=axs.ravel().tolist(), fraction=0.046, pad=0.04)
    cbar.set_label('|u|')

    # Guardar figura combinada
    plt.savefig("lbm_results_subplots.png", dpi=180)
    plt.show()

if __name__ == "__main__":
    main()