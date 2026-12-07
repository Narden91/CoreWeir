//! PCI bus ID normalization and cross-backend device matching helpers.

/// Normalizes a PCI bus ID (`"0000:01:00.0"` or `"00000000:01:00.0"`, any case) to
/// canonical lowercase 8-hex-digit domain form `"dddddddd:bb:dd.f"`.
pub fn normalize_pci_bus_id(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let mut parts = trimmed.split(':');
    let domain_str = parts.next()?;
    let bus_str = parts.next()?;
    let dev_func_str = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    let (dev_str, func_str) = match dev_func_str.split_once('.') {
        Some((d, f)) => (d, f),
        None => (dev_func_str, "0"),
    };
    if [domain_str, bus_str, dev_str, func_str]
        .iter()
        .any(|s| s.is_empty() || !s.bytes().all(|b| b.is_ascii_hexdigit()))
    {
        return None;
    }
    let domain = u32::from_str_radix(domain_str, 16).ok()?;
    let bus = u32::from_str_radix(bus_str, 16).ok()?;
    let dev = u32::from_str_radix(dev_str, 16).ok()?;
    let func = u32::from_str_radix(func_str, 16).ok()?;
    if bus > 0xff || dev > 0x1f || func > 7 {
        return None;
    }
    Some(format!("{domain:08x}:{bus:02x}:{dev:02x}.{func:x}"))
}

/// Returns `true` iff both PCI bus ID strings parse and normalize to the same canonical address.
pub fn pci_bus_ids_match(a: &str, b: &str) -> bool {
    match (normalize_pci_bus_id(a), normalize_pci_bus_id(b)) {
        (Some(na), Some(nb)) => na == nb,
        _ => false,
    }
}

/// Finds the device index in `0..count` matching `target_pci` after normalization.
///
/// Falls back to `fallback_single_idx` **only** when `target_pci` does not yield a
/// normalized PCI bus ID and `count == 1` (single-GPU/SoC hosts).
pub fn find_matching_device_index<F>(
    target_pci: Option<&str>,
    count: u32,
    fallback_single_idx: Option<u32>,
    mut pci_at: F,
) -> Option<u32>
where
    F: FnMut(u32) -> Option<String>,
{
    if let Some(want) = target_pci.and_then(normalize_pci_bus_id) {
        return (0..count).find(|&idx| {
            pci_at(idx)
                .as_deref()
                .and_then(normalize_pci_bus_id)
                .as_deref()
                == Some(want.as_str())
        });
    }
    if count == 1 {
        return fallback_single_idx.filter(|&idx| idx < count);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_pci_bus_id_validates_hex_and_pci_ranges() {
        assert_eq!(
            normalize_pci_bus_id("0000:01:00.0"),
            Some("00000000:01:00.0".to_string())
        );
        assert_eq!(
            normalize_pci_bus_id("00000000:ff:1f.7"),
            Some("00000000:ff:1f.7".to_string())
        );
        assert_eq!(
            normalize_pci_bus_id("0000:AB:0C"),
            Some("00000000:ab:0c.0".to_string())
        );
        assert_eq!(normalize_pci_bus_id("0000:+1:00.0"), None);
        assert_eq!(normalize_pci_bus_id("+000:01:00.0"), None);
        assert_eq!(normalize_pci_bus_id("0000:100:00.0"), None);
        assert_eq!(normalize_pci_bus_id("0000:01:20.0"), None);
        assert_eq!(normalize_pci_bus_id("0000:01:00.8"), None);
        assert_eq!(normalize_pci_bus_id("0000:01:00."), None);
        assert_eq!(normalize_pci_bus_id(""), None);
    }

    #[test]
    fn find_matching_device_index_matches_normalized_and_guards_multi_gpu() {
        let pcis = ["00000000:01:00.0", "00000000:02:00.0"];
        assert_eq!(
            find_matching_device_index(Some("0000:02:00.0"), 2, Some(0), |i| {
                pcis.get(i as usize).map(|s| (*s).to_string())
            }),
            Some(1)
        );
        assert_eq!(
            find_matching_device_index(Some("0000:03:00.0"), 2, Some(0), |i| {
                pcis.get(i as usize).map(|s| (*s).to_string())
            }),
            None
        );
        // Empty PCI falls back only on single-GPU hosts.
        assert_eq!(
            find_matching_device_index(None, 2, Some(0), |_| None),
            None
        );
        assert_eq!(
            find_matching_device_index(None, 1, Some(0), |_| None),
            Some(0)
        );
    }
}
