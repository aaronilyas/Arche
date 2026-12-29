// Classical wave propagation, geometric optics, acoustics, and quantum-optical relations.
import core::traits;

// Kinematic properties of a harmonic traveling wave.
trait HasWave {
    lambda: m;          // wavelength
    freq: Hz;           // frequency
    v_wave: m/s;        // phase speed
    k_wave: 1/m;        // angular wavenumber
}

// Paraxial thin-lens and refractive-index quantities.
trait HasOptics {
    n_index: 1;         // refractive index
    f_lens: m;          // focal length
    d_obj: m;           // object distance
    d_img: m;           // image distance
}

field WavePropagation : HasWave + HasContinuum {
    amp: m;             // wave amplitude
    intensity: W/m^2;   // energy flux intensity

    regime: lambda > 0;
    regime: freq > 0;
    regime: v_wave > 0;
    regime: k_wave > 0;
    regime: L > 0;
    regime: intensity >= 0;
    assume: v_wave <= c;        // causal propagation speed bound
}

field GeometricOptics : HasOptics {
    lambda_opt: m;      // optical wavelength
    aperture: m;        // limiting aperture diameter

    regime: n_index >= 1;
    regime: d_obj > 0;
    regime: lambda_opt > 0;
    regime: aperture > 0;
    assume: lambda_opt < 0.01 * aperture;   // ray-optics short-wavelength limit
}

// Phase speed of a periodic wave v = f * lambda.
fn wave_speed(freq: Hz, lambda: m) -> m/s {
    freq * lambda
}

// Photon energy from frequency E = h * f.
fn photon_energy(freq: Hz) -> J {
    h * freq
}

// Photon energy from vacuum wavelength E = h * c / lambda.
fn photon_energy_wavelength(lambda: m) -> J {
    h * c / lambda
}

// Non-relativistic de Broglie wavelength lambda = h / (m * v).
fn de_broglie_wavelength(mass: kg, v_part: m/s) -> m {
    h / (mass * v_part)
}

// Thin-lens image distance 1 / d_i = 1 / f - 1 / d_o.
fn thin_lens_image(f_lens: m, d_obj: m) -> m {
    1 / (1 / f_lens - 1 / d_obj)
}

// Snell's law sine of refracted angle sin(theta_2) = (n_1 / n_2) * sin(theta_1).
fn snell_refraction_sin(n1: 1, theta1: rad, n2: 1) -> 1 {
    n1 * sin(theta1) / n2
}

// Classical acoustic Doppler shifted frequency with moving observer and source.
fn doppler_observed_freq(f_src: Hz, v_wave: m/s, v_obs: m/s, v_src: m/s) -> Hz {
    f_src * (v_wave + v_obs) / (v_wave - v_src)
}

// Fundamental frequency of a taut string f_1 = sqrt(T / mu) / (2 * L).
fn string_fundamental_freq(length: m, tension: N, mu_lin: kg/m) -> Hz {
    sqrt(tension / mu_lin) / (2 * length)
}

// Brewster polarization angle theta_B = atan(n_2 / n_1).
fn brewster_angle(n1: 1, n2: 1) -> rad {
    atan(n2 / n1)
}
