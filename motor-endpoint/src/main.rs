use std::{collections::BTreeMap, error::Error, fs, time::Duration};
use rustypot::{bus::Bus, servo::feetech::sts3215::DEFINITION};

fn snapshot(bus: &mut Bus) -> Result<BTreeMap<String, i64>, Box<dyn Error>> {
    let mut data = BTreeMap::new();
    for id in 1..=6 {
        for name in ["id", "model", "torque_enable", "lock", "homing_offset",
            "min_position_limit", "max_position_limit", "operating_mode",
            "p_coefficient", "i_coefficient", "d_coefficient",
            "min_voltage_limit", "max_voltage_limit", "max_temperature_limit",
            "max_torque_limit", "protection_current", "return_delay_time"] {
            data.insert(format!("{id}.{name}"), bus.read_register(id, name)?);
        }
    }
    Ok(data)
}

fn main() -> Result<(), Box<dyn Error>> {
    let apply = std::env::args().any(|a| a == "--apply");
    let port = serialport::new("/dev/cu.usbmodem5B901014641", 1_000_000)
        .timeout(Duration::from_millis(150)).open()?;
    let mut bus = Bus::new(port, (1..=6).map(|id| (id, DEFINITION)).collect());
    let before = snapshot(&mut bus)?;
    for id in 1..=6 {
        if before[&format!("{id}.torque_enable")] != 0 {
            return Err(format!("Motor {id} torque is enabled; no changes made").into());
        }
        if before[&format!("{id}.model")] != 777 {
            return Err("Unexpected motor model".into());
        }
    }
    let old = before["1.max_position_limit"];
    if old != 3284 {
        return Err(format!("Unexpected original pan maximum {old}").into());
    }
    let path = "penny-rua/pan-motor-settings.before-extension.json";
    if std::path::Path::new(path).exists() {
        return Err("Backup already exists; inspect before repeating".into());
    }
    fs::write(path, serde_json::to_string_pretty(&before)? + "\n")?;
    if !apply {
        println!("Snapshot saved; no motor settings changed");
        return Ok(());
    }
    let lock = before["1.lock"];
    let write = (|| -> Result<(), Box<dyn Error>> {
        if lock != 0 { bus.write_register(1, "lock", 0)?; }
        bus.write_register(1, "max_position_limit", 3546)?;
        if lock != 0 { bus.write_register(1, "lock", lock)?; }
        let after = snapshot(&mut bus)?;
        let mut expected = before.clone();
        expected.insert("1.max_position_limit".into(), 3546);
        if after != expected { return Err("Verification mismatch".into()); }
        fs::write("penny-rua/pan-motor-settings.after-extension.json",
                  serde_json::to_string_pretty(&after)? + "\n")?;
        Ok(())
    })();
    if let Err(error) = write {
        let rollback = (|| -> Result<(), Box<dyn Error>> {
            bus.write_register(1, "lock", 0)?;
            bus.write_register(1, "max_position_limit", old)?;
            bus.write_register(1, "lock", lock)?;
            if snapshot(&mut bus)? != before { return Err("Rollback verification mismatch".into()); }
            Ok(())
        })();
        return Err(format!("Update failed: {error}; rollback: {rollback:?}").into());
    }
    println!("Verified motor 1 maximum 3284 -> 3546. All other sampled settings unchanged. All torque off.");
    Ok(())
}
