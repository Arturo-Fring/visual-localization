// Experimental Gazebo Classic 11 contact adapter for a four-wheel KUKA youBot.
// Keeps the anisotropic roller-friction axis fixed to the chassis even while
// wheel_link_* spins. Otherwise SDF fdir1 rotates with its wheel's collision.
// This is an approximation (one sphere per mecanum wheel), NOT physical rollers.
#include <array>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <gazebo/common/Events.hh>
#include <gazebo/gazebo.hh>
#include <gazebo/physics/physics.hh>
#include <gazebo/physics/ode/ODESurfaceParams.hh>
#include <ignition/math/Vector3.hh>

namespace gazebo {
class UirsMecanumFrictionPlugin : public ModelPlugin {
 public:
  void Load(physics::ModelPtr model, sdf::ElementPtr sdf) override {
    model_ = model;
    const auto world = model_->GetWorld();
    if (!world || !world->Physics() || world->Physics()->GetType() != "ode") {
      gzerr << "[uirs_mecanum_friction] Only ODE physics is supported.\n";
      return;
    }

    const std::string base_name =
        sdf->HasElement("baseLink") ? sdf->Get<std::string>("baseLink") : "base_link";
    base_ = model_->GetLink(base_name);
    if (!base_) {
      gzerr << "[uirs_mecanum_friction] Missing base link: " << base_name << "\n";
      return;
    }

    const double mu_primary = sdf->HasElement("muPrimary")
        ? sdf->Get<double>("muPrimary") : 1.0;
    const double mu_secondary = sdf->HasElement("muSecondary")
        ? sdf->Get<double>("muSecondary") : 0.05;
    if (mu_primary <= 0 || mu_secondary < 0 || mu_secondary >= mu_primary) {
      gzerr << "[uirs_mecanum_friction] Invalid anisotropic friction values.\n";
      return;
    }

    // Gripping directions in chassis XY. This is the same X-Mecanum sign
    // convention used by Askenavn's wheel-to-body kinematic matrix.
    const std::array<std::pair<const char*, ignition::math::Vector3d>, 4> spec = {{
        {"wheel_link_fl", {1, -1, 0}},
        {"wheel_link_fr", {1,  1, 0}},
        {"wheel_link_bl", {1,  1, 0}},
        {"wheel_link_br", {1, -1, 0}},
    }};

    for (const auto &entry : spec) {
      const auto link = model_->GetLink(entry.first);
      if (!link || link->GetCollisions().empty()) {
        gzerr << "[uirs_mecanum_friction] Missing wheel/collision: "
              << entry.first << "\n";
        return;
      }
      const auto collision = link->GetCollision(static_cast<unsigned int>(0));
      if (!collision || !collision->GetSurface()) {
        gzerr << "[uirs_mecanum_friction] Missing collision surface: "
              << entry.first << "\n";
        return;
      }
      auto* ode = dynamic_cast<physics::ODESurfaceParams*>(
          collision->GetSurface().get());
      if (!ode || !ode->FrictionPyramid()) {
        gzerr << "[uirs_mecanum_friction] Expected ODE surface: "
              << entry.first << "\n";
        return;
      }
      ode->FrictionPyramid()->SetMuPrimary(mu_primary);
      ode->FrictionPyramid()->SetMuSecondary(mu_secondary);
      auto preferred = entry.second;
      preferred.Normalize();
      wheels_.push_back({link, ode, preferred});
    }

    // fdir1 is expressed in the collision-local frame. At each physics step,
    // rotate the fixed chassis direction into the spinning wheel frame:
    // d_wheel = R_world_wheel^-1 * R_world_base * d_base.
    // For a wheel spinning about Y this counter-rotates the fdir1 X/Z
    // components, unlike a static URDF fdir1=1 +/-1 0.
    update_connection_ = event::Events::ConnectWorldUpdateBegin(
        std::bind(&UirsMecanumFrictionPlugin::Update, this));
    gzmsg << "[uirs_mecanum_friction] Dynamic contact frame enabled on "
          << wheels_.size() << " wheels; mu1=" << mu_primary
          << ", mu2=" << mu_secondary << "\n";
  }

 private:
  struct Wheel {
    physics::LinkPtr link;
    physics::ODESurfaceParams* ode;
    ignition::math::Vector3d preferred_in_base;
  };

  void Update() {
    const auto base_orientation = base_->WorldPose().Rot();
    for (auto &wheel : wheels_) {
      const auto preferred_world =
          base_orientation.RotateVector(wheel.preferred_in_base);
      const auto wheel_orientation = wheel.link->WorldPose().Rot();
      auto local_dir = wheel_orientation.RotateVectorReverse(preferred_world);
      local_dir.Normalize();
      wheel.ode->FrictionPyramid()->direction1 = local_dir;
    }
  }

  physics::ModelPtr model_;
  physics::LinkPtr base_;
  std::vector<Wheel> wheels_;
  event::ConnectionPtr update_connection_;
};
GZ_REGISTER_MODEL_PLUGIN(UirsMecanumFrictionPlugin)
}  // namespace gazebo
