/*
 * SLIDE fault dataset generator - simplified 20S version
 * Keep only this block in paperCode.cpp if your goal is multi-fault, multi-profile data generation.
 */

#include "slide.hpp"
#include "paperCode.hpp"
#include "types/Status.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace slide;
namespace fs = std::filesystem;

namespace slide::paperCode::paper2022 {

// =========================
// 1. Global dataset settings
// =========================

constexpr int PACK_N = 20;
constexpr double DT = 1.0;
constexpr int PRE_REST_SECONDS = 60;
constexpr int POST_ROUND_REST_SECONDS = 60;
constexpr double TARGET_CAPACITY_AH = 2.6;
constexpr double SLIDE_DEFAULT_CAPACITY_AH = 16.0;
constexpr double CAP_SCALE_BASE = TARGET_CAPACITY_AH / SLIDE_DEFAULT_CAPACITY_AH;
constexpr double R_SCALE_BASE = (SLIDE_DEFAULT_CAPACITY_AH / TARGET_CAPACITY_AH) * 3.0;
constexpr double CELL_V_MIN = 2.75;
constexpr double CELL_V_MAX = 4.20;

// If your current profiles are already scaled to the target pack, keep 1.0.
// If they are 107 Ah vehicle-pack currents, use TARGET_CAPACITY_AH / 107.0.
constexpr double PROFILE_CURRENT_SCALE = 1.0;

// =========================
// 2. Fault definition
// =========================

enum class FaultType {
    Normal,
    ISC,            // internal short circuit / self-discharge, parameter = R_isc [Ohm]
    SOCImbalance,   // parameter = fault-cell initial SOC, e.g. 0.60
    SensorNoise,    // parameter = fault-cell voltage noise std [V]
    SensorBias,     // parameter = fault-cell voltage bias [V]
    HighResistance, // parameter = resistance multiplier, e.g. 1.5 or 2.5
    LowCapacity     // optional, parameter = capacity multiplier, e.g. 0.90
};

struct SampleConfig {
    std::string profile_name;
    int sample_id = 1;
    FaultType fault = FaultType::Normal;
    int fault_cell_idx = -1;      // 0-based; -1 for normal
    double fault_param = 0.0;
    int rounds = 5;
    unsigned seed = 42;
    std::string out_dir = "results/dataset_simplified";
};

static std::string fault_name(FaultType f)
{
    switch (f) {
        case FaultType::Normal:         return "normal";
        case FaultType::ISC:            return "ISC";
        case FaultType::SOCImbalance:   return "SOC";
        case FaultType::SensorNoise:    return "sensor_noise";
        case FaultType::SensorBias:     return "sensor_bias";
        case FaultType::HighResistance: return "HIR";
        case FaultType::LowCapacity:    return "CAP";
    }
    return "unknown";
}

static std::string param_tag(double x, int precision = 3)
{
    std::ostringstream ss;
    ss << std::fixed << std::setprecision(precision) << x;
    std::string s = ss.str();
    std::replace(s.begin(), s.end(), '.', 'p');
    std::replace(s.begin(), s.end(), '-', 'm');
    return s;
}

// =========================
// 3. Common helpers
// =========================

static std::vector<double> load_profile_data(const std::string& filename)
{
    std::vector<double> data;
    std::ifstream file(filename);

    if (!file.is_open()) {
        std::cerr << "[Error] Cannot open profile file: " << filename << "\n";
        return data;
    }

    std::string line;
    while (std::getline(file, line)) {
        if (line.empty()) continue;
        try {
            // SLIDE convention: positive current = discharge, negative current = charge.
            data.push_back(std::stod(line) * PROFILE_CURRENT_SCALE);
        } catch (...) {
            // skip header or non-numeric lines
        }
    }

    std::cout << "Loaded profile: " << filename << " (" << data.size() << " points)\n";
    return data;
}

static DEG_ID make_deg_model()
{
    // Lightweight degradation setting for data generation.
    // This avoids spending too much time on long-term ageing while keeping SPM dynamics.
    DEG_ID deg;
    deg.SEI_id.add_model(1);
    deg.SEI_porosity = 0;
    deg.CS_id.add_model(0);
    deg.CS_diffusion = 0;
    deg.LAM_id.add_model(0);
    deg.pl_id = 0;
    return deg;
}

static void set_cell_soc_physical(Cell_SPM* c, double soc)
{
    soc = std::clamp(soc, 0.0, 1.0);

    // Stoichiometry mapping used in your previous code.
    const double neg_x_0 = 0.098;
    const double neg_x_100 = 0.860;
    const double pos_y_0 = 0.978;
    const double pos_y_100 = 0.400;

    const double cn_target = neg_x_0 + soc * (neg_x_100 - neg_x_0);
    const double cp_target = pos_y_0 + soc * (pos_y_100 - pos_y_0);

    c->setC(cp_target, cn_target);
    c->getStateObj().SOC() = soc;
}

static void write_voltage_header(std::ofstream& out)
{
    for (int i = 0; i < PACK_N; ++i) {
        out << "cell" << (i + 1) << (i == PACK_N - 1 ? "" : ",");
    }
    out << "\n";
}

class FaultSensor {
    std::default_random_engine gen;
    std::normal_distribution<double> noise;
    double bias;
    double noise_state = 0.0;
    double alpha;
    double adc_lsb;

public:
    FaultSensor(unsigned seed, double noise_std, double bias_v, double alpha_ = 0.995, double adc_lsb_ = 0.001)
        : gen(seed), noise(0.0, noise_std), bias(bias_v), alpha(alpha_), adc_lsb(adc_lsb_) {}

    double read(double true_v)
    {
        const double w = noise(gen);
        noise_state = alpha * noise_state + (1.0 - alpha) * w;
        double measured = true_v + bias + noise_state;
        if (adc_lsb > 0.0) measured = std::round(measured / adc_lsb) * adc_lsb;
        return measured;
    }
};

// =========================
// 4. Build one 20S pack
// =========================

static Deep_ptr<Module_s> build_20s_module(const SampleConfig& cfg)
{
    DEG_ID deg = make_deg_model();

    std::default_random_engine gen(cfg.seed);
    std::normal_distribution<double> distr_c(1.0, 0.01);
    std::normal_distribution<double> distr_r(1.0, 0.02);
    std::normal_distribution<double> distr_soc(0.90, 0.005);

    Deep_ptr<StorageUnit> cells[PACK_N];

    for (int i = 0; i < PACK_N; ++i) {
        double cap_scale = CAP_SCALE_BASE;
        double r_scale = R_SCALE_BASE;
        double soc = std::clamp(distr_soc(gen), 0.85, 0.95);

        if (i == cfg.fault_cell_idx) {
            if (cfg.fault == FaultType::LowCapacity) {
                cap_scale *= cfg.fault_param;              // e.g. 0.90 means 90% capacity
            } else if (cfg.fault == FaultType::HighResistance) {
                r_scale *= cfg.fault_param;                // e.g. 2.5 means 2.5x resistance
            } else if (cfg.fault == FaultType::SOCImbalance) {
                soc = std::clamp(cfg.fault_param, 0.05, 0.95); // e.g. 0.60
            }
        }

        auto c = make<Cell_SPM>(
            "cell" + std::to_string(i + 1),
            deg,
            distr_c(gen) * cap_scale,
            distr_r(gen) * r_scale,
            1.0,
            1.0
        );

        set_cell_soc_physical(c.get(), soc);
        c->setT(settings::T_ENV);
        c->setTenv(settings::T_ENV);
        cells[i] = std::move(c);
    }

    auto module20S = make<Module_s>("module20S", settings::T_ENV, false, false, PACK_N, 1, 1);
    module20S->setSUs(cells, true, true);
    return module20S;
}

// =========================
// 5. Fault step and recording
// =========================

static bool step_once(Deep_ptr<Module_s>& module20S, const SampleConfig& cfg, double pack_current_A)
{
    Status s = module20S->setCurrent(pack_current_A);

    // ISC / self-discharge: add leakage current only to the faulty cell.
    // R_isc must be positive; smaller R means stronger leakage.
    if (cfg.fault == FaultType::ISC && cfg.fault_cell_idx >= 0 && cfg.fault_param > 0.0) {
        Cell_SPM* fcell = dynamic_cast<Cell_SPM*>((*module20S)[cfg.fault_cell_idx].get());
        if (fcell != nullptr) {
            const double I_isc = fcell->V() / cfg.fault_param;
            fcell->setCurrent(pack_current_A + I_isc);
        }
    }

    const double v_pack = module20S->V();
    if ((pack_current_A > 0.0 && v_pack < CELL_V_MIN * PACK_N) ||
        (pack_current_A < 0.0 && v_pack > CELL_V_MAX * PACK_N) ||
        !slide::isStatusOK(s)) {
        return false;
    }

    try {
        module20S->timeStep_CC(DT, 1);
    } catch (...) {
        return false;
    }

    return true;
}

static void record_voltages(std::ofstream& out,
                            Deep_ptr<Module_s>& module20S,
                            const SampleConfig& cfg,
                            std::vector<FaultSensor>& sensors)
{
    auto& active_SUs = module20S->getSUs();

    for (int i = 0; i < PACK_N; ++i) {
        double v = active_SUs[i]->V();

        // Sensor faults affect measured voltage only, not the true electrochemical state.
        if ((cfg.fault == FaultType::SensorNoise || cfg.fault == FaultType::SensorBias) &&
            i == cfg.fault_cell_idx) {
            v = sensors[i].read(v);
        }

        out << v << (i == PACK_N - 1 ? "" : ",");
    }
    out << "\n";
}

// =========================
// 6. Generate one sample
// =========================

static void generate_one_sample(const SampleConfig& cfg)
{
    const std::string profile_file = cfg.profile_name + ".csv";
    std::vector<double> profile = load_profile_data(profile_file);
    if (profile.empty()) return;

    const std::string class_dir = cfg.out_dir + "/" + fault_name(cfg.fault);
    fs::create_directories(class_dir);

    std::ostringstream filename;
    filename << class_dir << "/"
             << fault_name(cfg.fault) << "_" << cfg.profile_name
             << "_cell" << std::setfill('0') << std::setw(2) << (cfg.fault_cell_idx + 1)
             << "_p" << param_tag(cfg.fault_param)
             << "_" << std::setw(3) << cfg.sample_id << ".csv";

    auto module20S = build_20s_module(cfg);

    std::ofstream out(filename.str());
    out << std::fixed << std::setprecision(5);
    write_voltage_header(out);

    std::vector<FaultSensor> sensors;
    sensors.reserve(PACK_N);
    for (int i = 0; i < PACK_N; ++i) {
        const bool is_fault_cell = (i == cfg.fault_cell_idx);
        const double noise_std = (cfg.fault == FaultType::SensorNoise && is_fault_cell) ? cfg.fault_param : 0.0;
        const double bias_v = (cfg.fault == FaultType::SensorBias && is_fault_cell) ? cfg.fault_param : 0.0;
        sensors.emplace_back(cfg.seed + 1000 + i, noise_std, bias_v);
    }

    // Initial relaxation. For ISC, leakage is also active during rest.
    for (int t = 0; t < PRE_REST_SECONDS; ++t) {
        if (!step_once(module20S, cfg, 0.0)) break;
    }
    record_voltages(out, module20S, cfg, sensors);

    bool stop = false;
    for (int round = 1; round <= cfg.rounds && !stop; ++round) {
        for (double I : profile) {
            if (!step_once(module20S, cfg, I)) {
                stop = true;
                break;
            }
            record_voltages(out, module20S, cfg, sensors);
        }

        // Short rest between repeated drive cycles.
        for (int t = 0; t < POST_ROUND_REST_SECONDS && !stop; ++t) {
            if (!step_once(module20S, cfg, 0.0)) {
                stop = true;
                break;
            }
        }
    }

    out.close();
    std::cout << "Saved: " << filename.str() << "\n";
}

// =========================
// 7. Dataset entrance
// =========================

void generate_fault_dataset_simplified()
{
    const std::string base_out_dir = "results/dataset_simplified_20s";
    const std::vector<std::string> profiles = {"FUDS", "UDDS", "US06"};

    const int NUM_NORMAL = 12;
    const int NUM_PER_FAULT_LEVEL = 20;

    const std::vector<double> isc_resistances = {25.0, 50.0, 90.0, 100.0};
    const std::vector<double> soc_levels = {0.60};
    const std::vector<double> sensor_noise_stds = {0.010, 0.020};  // 10 mV, 20 mV
    const std::vector<double> sensor_biases = {0.020, -0.020};     // +/-20 mV
    const std::vector<double> hir_multipliers = {1.5, 2.5};
    const std::vector<double> cap_multipliers = {0.95, 0.90, 0.84}; // optional

    fs::create_directories(base_out_dir);

    std::cout << "========== Starting simplified SLIDE fault dataset generation ==========" << std::endl;

    for (const auto& profile : profiles) {
        // Normal samples
        for (int i = 1; i <= NUM_NORMAL; ++i) {
            SampleConfig cfg;
            cfg.profile_name = profile;
            cfg.sample_id = i;
            cfg.fault = FaultType::Normal;
            cfg.fault_cell_idx = -1;
            cfg.fault_param = 0.0;
            cfg.rounds = 5;
            cfg.seed = 42 + i * 1000;
            cfg.out_dir = base_out_dir;
            generate_one_sample(cfg);
        }

        auto gen_fault_group = [&](FaultType fault, const std::vector<double>& params, int rounds) {
            for (double p : params) {
                for (int i = 1; i <= NUM_PER_FAULT_LEVEL; ++i) {
                    SampleConfig cfg;
                    cfg.profile_name = profile;
                    cfg.sample_id = i;
                    cfg.fault = fault;
                    cfg.fault_cell_idx = (i - 1) % PACK_N;
                    cfg.fault_param = p;
                    cfg.rounds = rounds;
                    cfg.seed = 42 + i * 1000 + cfg.fault_cell_idx + static_cast<unsigned>(std::abs(p) * 1000);
                    cfg.out_dir = base_out_dir;
                    generate_one_sample(cfg);
                }
            }
        };

        gen_fault_group(FaultType::ISC, isc_resistances, 2);
        gen_fault_group(FaultType::SOCImbalance, soc_levels, 10);
        gen_fault_group(FaultType::SensorNoise, sensor_noise_stds, 5);
        gen_fault_group(FaultType::SensorBias, sensor_biases, 5);
        gen_fault_group(FaultType::HighResistance, hir_multipliers, 5);

        // Keep this line only if your paper still uses low-capacity as a class.
        gen_fault_group(FaultType::LowCapacity, cap_multipliers, 5);
    }

    std::cout << "========== Dataset generation complete ==========" << std::endl;
    std::cout << "Output directory: " << base_out_dir << std::endl;
}

} // namespace slide::paperCode::paper2022
