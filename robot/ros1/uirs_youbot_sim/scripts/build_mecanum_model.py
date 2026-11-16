#!/usr/bin/env python3
"""Create a four-driven-wheel Gazebo youBot while preserving upstream body/arm.

This is a *simulation adapter*; does not modify the a2s or Askenavn sources.
It deliberately keeps the four-wheel motor interface used by the Askenavn
MecanumDriveController, but maps physical drive motors to wheel_joint_*.

Do not confuse this approximate contact model with individual free rollers.
"""
import argparse
import subprocess
import sys
import xml.etree.ElementTree as ET


WHEELS = ("fl", "fr", "bl", "br")
LEFT_WHEELS = {"fl", "bl"}
# X-configuration. Approximate preferred roller directions in each wheel frame.
ROLLER_DIRECTIONS = {
    "fl": "1 -1 0",
    "fr": "1 1 0",
    "bl": "1 1 0",
    "br": "1 -1 0",
}


def require(root, query):
    item = root.find(query)
    if item is None:
        raise ValueError("Unexpected upstream youBot URDF: missing " + query)
    return item


def adapt_mecanum_model(urdf, friction_mode="static"):
    """Return a wheel-driven youBot URDF; never use for a physical robot."""
    if friction_mode not in ("static", "dynamic"):
        raise ValueError("friction_mode must be static or dynamic")
    root = ET.fromstring(urdf)
    if root.tag != "robot":
        raise ValueError("Expected URDF <robot> root")

    caster_names = {"caster_joint_" + corner for corner in WHEELS}
    for corner in WHEELS:
        # Unlike steered wheels, real youBot Mecanum wheel modules do not yaw.
        steer = require(root, "./joint[@name='caster_joint_%s']" % corner)
        steer.set("type", "fixed")
        for child in list(steer):
            if child.tag in ("axis", "limit", "dynamics", "safety_controller"):
                steer.remove(child)

        drive = require(root, "./joint[@name='wheel_joint_%s']" % corner)
        if drive.get("type") != "continuous":
            raise ValueError("Expected continuous wheel drive joint: " + corner)
        axis = require(drive, "./axis")
        # Askenavn's controller sends NEGATIVE commands to left joints and
        # positive commands to right joints. Reverse left joint axes to match.
        axis.set("xyz", "0 -1 0" if corner in LEFT_WHEELS else "0 1 0")

        # One contact point per wheel approximates rollers without inventing
        # mechanical transmissions. The explicit 45deg friction is an
        # experimental *surrogate*, not a verified roller contact model.
        wheel = require(root, "./link[@name='wheel_link_%s']" % corner)
        geometry = require(wheel, "./collision/geometry")
        for element in list(geometry):
            geometry.remove(element)
        ET.SubElement(geometry, "sphere", {"radius": "0.0475"})

        tag = ET.SubElement(root, "gazebo", {"reference": "wheel_link_" + corner})
        ET.SubElement(tag, "mu1").text = "1.0"
        ET.SubElement(tag, "mu2").text = "0.05"
        ET.SubElement(tag, "fdir1").text = ROLLER_DIRECTIONS[corner]

    if friction_mode == "dynamic":
        # Gazebo ODE plugin updates fdir1 against the chassis orientation.
        gazebo = ET.SubElement(root, "gazebo")
        plugin = ET.SubElement(gazebo, "plugin", {
            "name": "uirs_mecanum_friction",
            "filename": "libuirs_mecanum_friction_plugin.so",
        })
        ET.SubElement(plugin, "baseLink").text = "base_link"
        ET.SubElement(plugin, "muPrimary").text = "1.0"
        ET.SubElement(plugin, "muSecondary").text = "0.05"

    # Avoid attempting to initialize velocity motors for now-fixed caster axes.
    for trans in list(root.findall("transmission")):
        driven = trans.find("joint")
        if driven is not None and driven.get("name") in caster_names:
            root.remove(trans)
    for corner in WHEELS:
        if not any(
            (t.find("joint") is not None and
             t.find("joint").get("name") == "wheel_joint_" + corner)
            for t in root.findall("transmission")
        ):
            raise ValueError("Missing wheel drive transmission: " + corner)

    return ET.tostring(root, encoding="unicode")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="our xacro, including upstream youBot and camera")
    for field in ("x", "y", "z", "roll", "pitch", "yaw"):
        parser.add_argument("--camera-" + field, default=None)
    parser.add_argument("--friction-mode", choices=("static", "dynamic"),
                        default="dynamic", help="dynamic compensates fdir1 for wheel spin")
    options = parser.parse_args(argv)

    args = ["xacro", options.source]
    for field in ("x", "y", "z", "roll", "pitch", "yaw"):
        value = getattr(options, "camera_" + field)
        if value is not None:
            args.append("camera_" + field + ":=" + str(value))
    try:
        expanded = subprocess.run(args, check=True, text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        sys.stdout.write(adapt_mecanum_model(expanded.stdout, options.friction_mode))
    except (OSError, subprocess.CalledProcessError, ValueError, ET.ParseError) as exc:
        print("Unable to build UIRS Mecanum robot description: " + str(exc),
              file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
