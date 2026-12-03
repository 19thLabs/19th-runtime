// Minimal static-linking check for libtfp_sdk.a with Zig + musl.
// Prints the linked C ABI and column-packet versions; see sdk/native/tfp_run.c for a full inference example.
const std = @import("std");
const c = @cImport({
    @cInclude("tfp.h");
});

pub fn main() !void {
    const abi = c.tfp_abi_version();
    const col_ver = c.tfp_column_packet_version();
    const out = std.io.getStdOut().writer();
    try out.print("19th-runtime Zig static link check OK: abi_version={} column_packet_version={}\n", .{ abi, col_ver });
}
