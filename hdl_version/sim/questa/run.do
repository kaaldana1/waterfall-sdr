#------------------------------------------------------------------------------
# File        : sim/questa/run.do
# Description : Compile + run one testbench in Questa (or ModelSim) Intel FPGA
#               Starter Edition, the simulator that comes with Quartus Prime Lite.
#               Sources and compile order come from hdl_version.f.
#
# Use (Questa transcript, after  cd <repo>/hdl_version/sim/questa ):
#   do run.do                                   tb_top on the synthetic tone (../vectors)
#   set CFG_DIR ../../../output; do run.do      tb_top on the radio samples
#   set TB tb_fft_butterfly; do run.do          butterfly unit test
#   set WAVES 1; do run.do                      also open the wave window with top's signals
# Command line (no GUI):
#   vsim -c -do "do run.do; quit -f"
#
# Outputs land in this folder: rtl_power.txt, rtl_power.hex, waterfall.bin (tb_top),
# transcript, work/. All of them are git-ignored.
#------------------------------------------------------------------------------

if {![info exists TB]}      { set TB tb_top }
if {![info exists CFG_DIR]} { set CFG_DIR ../vectors }
if {![info exists WAVES]}   { set WAVES 0 }

set HDL [file normalize ../..]

# sample_cfg.svh with this machine's paths -> ./cfg (searched before anything else)
set localize_cfg_library 1
source $HDL/scripts/localize_cfg.tcl
localize_cfg $CFG_DIR cfg

# sources from hdl_version.f, skipping comments and its +incdir lines
set sources {}
set filelist [open $HDL/hdl_version.f r]
foreach line [split [read $filelist] "\n"] {
    set line [string trim $line]
    if {$line eq "" || [string match "//*" $line] || [string match "+*" $line]} { continue }
    lappend sources [file join $HDL $line]
}
close $filelist
lappend sources [file join $HDL tb $TB.sv]

if {[file exists work]} { vdel -lib work -all }
vlib work
vlog -sv -work work +incdir+[file normalize cfg] +incdir+$HDL/rtl/pkg {*}$sources

# -onfinish stop: keep the GUI open after $finish so you can read the transcript / waves
if {$WAVES} {
    vsim -voptargs=+acc -onfinish stop work.$TB
    if {$TB eq "tb_top"} {
        add wave -divider top
        add wave sim:/tb_top/dut/clk sim:/tb_top/dut/rst sim:/tb_top/dut/current_state
        add wave -divider avalon
        add wave sim:/tb_top/avs_*
        add wave -divider top_ports_and_wires
        add wave sim:/tb_top/dut/*
    } else {
        add wave sim:/$TB/*
    }
} else {
    vsim -onfinish stop work.$TB
}
run -all
