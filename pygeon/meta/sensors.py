"""Meta-data provider for sensors."""

from pygeon.enums import SensorType

SENSOR_INFORMATION = {
    SensorType.CAMERA: {
        "manufacturer": "Teledyne FLIR",
        "type": "BFS-U3-16S2C",
        "lens": {"manufacturer": "Schneider Kreuznach", "modell": " Xenon Opal 2.8/12C"},
        "frequency": 50,
        "image_width": 1600,
        "image_height": 1100,
        "total_pixels": 1760000,
    },
    SensorType.INS: {
        "manufacturer": "SBG Systems",
        "type": "Ellipse2-D 4A3-B1-B1VB",
        "ekf_frequency": 200,
        "imu_frequency": 200,
        "magnetometer_frequency": 50,
    },
    SensorType.BAROMETER: {"manufacturer": "Bosch", "type": "BMP390"},
}


def getSensorSpecs(sensor_type: SensorType):
    """Get meta data for a sensor type."""

    if sensor_type not in SENSOR_INFORMATION.keys():
        raise ValueError(f"Unknown sensor type '{sensor_type}'")

    return SENSOR_INFORMATION[sensor_type]
