from dataclasses import dataclass, replace
import math

SOURCE="https://docs.waveshare.com/ST3215_Servo"
ARM_SOURCE="https://github.com/TheRobotStudio/SO-ARM100#sourcing-parts"
KG_CM_TO_NM=.0980665


@dataclass(frozen=True)
class ServoLimits:
    variant: str
    nominal_voltage_v: float
    voltage_range_v: tuple[float,float]
    rated_torque_nm: float
    stall_torque_nm: float
    no_load_speed_rad_s: float
    rated_current_a: float
    stall_current_a: float

    def torque_budget(self,kind):
        if kind=="rated":
            return self.rated_torque_nm
        if kind=="stall":
            return self.stall_torque_nm
        raise ValueError("Choose rated or stall; stall duration is not specified here")

    def for_simulation(self,board,*,budget="rated"):
        return replace(board,torque_limit=self.torque_budget(budget))


ST3215_12V=ServoLimits("ST3215 12V, candidate variant",12.,(6.,12.6),
    10*KG_CM_TO_NM,30*KG_CM_TO_NM,math.pi/3/.222,.9,2.7)
ST3215_7V4=ServoLimits("ST3215 7.4V, candidate variant",7.4,(4.,7.4),
    5*KG_CM_TO_NM,19.5*KG_CM_TO_NM,math.pi/3/.192,.65,2.5)
