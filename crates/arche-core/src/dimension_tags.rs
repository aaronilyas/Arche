//! Named dimension tags for diagram ports: `Current` instead of a unit such as `A`.
//! Input: `&str` CamelCase quantity name; output: `Option<Dimension>`.

use crate::units::Dimension;

const CHARGE: Dimension = Dimension::CURRENT.mul_const(Dimension::TIME);
const VOLTAGE: Dimension = Dimension::POWER.div_const(Dimension::CURRENT);
const MAGNETIC_FLUX: Dimension = VOLTAGE.mul_const(Dimension::TIME);
const MOLAR_FLOW: Dimension = Dimension::AMOUNT.div_const(Dimension::TIME);

/// One name per dimension: ports are compared by dimension, so `Torque` could not be told from `Energy`.
const TAGS: &[(&str, Dimension)] = &[
    ("Dimensionless", Dimension::DIMENSIONLESS),
    ("Length", Dimension::LENGTH),
    ("Area", Dimension::AREA),
    ("Volume", Dimension::VOLUME),
    ("Mass", Dimension::MASS),
    ("Time", Dimension::TIME),
    ("Frequency", Dimension::FREQUENCY),
    ("Velocity", Dimension::VELOCITY),
    ("Acceleration", Dimension::ACCELERATION),
    ("Force", Dimension::FORCE),
    ("Pressure", Dimension::PRESSURE),
    ("Energy", Dimension::ENERGY),
    ("Power", Dimension::POWER),
    ("Temperature", Dimension::TEMPERATURE),
    ("Amount", Dimension::AMOUNT),
    (
        "Concentration",
        Dimension::AMOUNT.div_const(Dimension::VOLUME),
    ),
    ("MolarFlow", MOLAR_FLOW),
    ("MolarFlux", MOLAR_FLOW.div_const(Dimension::AREA)),
    ("ReactionRate", MOLAR_FLOW.div_const(Dimension::VOLUME)),
    ("MassFlow", Dimension::MASS.div_const(Dimension::TIME)),
    ("VolumeFlow", Dimension::VOLUME.div_const(Dimension::TIME)),
    ("HeatFlux", Dimension::POWER.div_const(Dimension::AREA)),
    ("Current", Dimension::CURRENT),
    ("Charge", CHARGE),
    ("Voltage", VOLTAGE),
    ("Resistance", VOLTAGE.div_const(Dimension::CURRENT)),
    ("Conductance", Dimension::CURRENT.div_const(VOLTAGE)),
    ("Capacitance", CHARGE.div_const(VOLTAGE)),
    ("Inductance", MAGNETIC_FLUX.div_const(Dimension::CURRENT)),
    ("MagneticFlux", MAGNETIC_FLUX),
    ("LuminousIntensity", Dimension::LUMINOUS_INTENSITY),
];

/// Resolves a quantity name to its dimension; units are not quantity names.
pub fn named_dimension(name: &str) -> Option<Dimension> {
    let (_, dimension) = TAGS.iter().find(|(tag, _)| *tag == name)?;
    Some(*dimension)
}
