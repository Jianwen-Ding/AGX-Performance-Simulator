//! icmpsel / fcmpsel sources in uniform registers u128 and up: the source's flags carry bit 8 of the half index
//! (as an ALU source's do), which the executor once dropped, reading u(n - 128) instead.
use agx_sim::{func::{self, Dispatch, Memory}, kernels::{e, get_sr, store}};

fn run(sel: &str, uniforms: Vec<(usize, u32)>) -> Vec<u32> {
    let mut code = get_sr(80, 2);
    code.extend(e(sel));
    code.extend(store(3, 6, 2));
    let mut u = vec![(6, 0x10000), (7, 0)];
    u.extend(uniforms);
    let d = Dispatch { code, grid: [32, 1, 1], wg: [32, 1, 1], shared_bytes: 0, uniforms: u, num_registers: 8,
        max_steps: 100, placement: 0, launch: Default::default() };
    let mut mem = Memory::default();
    mem.map(0x10000, vec![0; 32 * 4]);
    func::run(&d, &mut mem).unwrap();
    mem.words(0x10000, 32).unwrap()
}

#[test]
fn cmpsel_reads_high_uniforms() {
    for (hi, lo) in [(130usize, 2usize), (128, 0), (255, 127)] {
        let u = vec![(lo, 0x1111_1111), (hi, 0x2222_2222)];
        // condition always true: the result is the first selected source
        let w = run(&format!("icmpsel ueq, r3, r2, r2, u{hi}, r2"), u.clone());
        assert!(w.iter().all(|&x| x == 0x2222_2222), "u{hi} as the selected source: {:x?}", &w[..4]);
        // compared: lane id == u130 (set to 5) selects 1
        let u = vec![(lo, 7), (hi, 5)];
        let w = run(&format!("icmpsel ueq, r3, r2, u{hi}, 1, 0"), u);
        let want: Vec<u32> = (0..32).map(|i| (i == 5) as u32).collect();
        assert_eq!(w, want, "u{hi} compared");
    }
}
