#------------------------------------------------------------------------------
# File        : quartus/create_project.tcl
# Description : Creates (or updates) the Quartus Prime Lite project for the
#               waterfall pipeline on the DE1-SoC (Cyclone V 5CSEMA5F31C6).
#
# Run from this folder in a terminal that has quartus_sh on the PATH
# (e.g. C:\intelFPGA_lite\<version>\quartus\bin64):
#   cd <repo>/hdl_version/quartus
#   quartus_sh -t create_project.tcl                    synthetic tone   (../sim/vectors)
#   quartus_sh -t create_project.tcl ../../output       radio samples    (c_version --get-samples)
#
# What it sets up
#   - device, top level (top), sources through ../hdl_version.qip, waterfall.sdc
#   - ./sample_cfg.svh: the chosen sample_cfg.svh with paths for THIS machine.
#     The project folder is searched for `include files first, so this copy wins
#     over the ../output one the .qip points at. Rerun the script whenever the
#     samples change (the ROM contents come from those hex files).
#   - clk on CLOCK_50 (PIN_AF14). top has no board pins yet (rst and the Avalon
#     port are for the HPS bridge), so they are VIRTUAL_PINs: the full design is
#     kept and you get real resource + timing numbers. See QUARTUS_GUIDE.md part B.
#------------------------------------------------------------------------------
load_package flow

set project waterfall
set cfg_dir ../sim/vectors
if {[info exists quartus(args)] && [llength $quartus(args)] >= 1} { set cfg_dir [lindex $quartus(args) 0] }

set localize_cfg_library 1
source ../scripts/localize_cfg.tcl
localize_cfg $cfg_dir .

if {[project_exists $project]} {
    project_open $project
} else {
    project_new $project
}

set_global_assignment -name FAMILY "Cyclone V"
set_global_assignment -name DEVICE 5CSEMA5F31C6
set_global_assignment -name TOP_LEVEL_ENTITY top
set_global_assignment -name PROJECT_OUTPUT_DIRECTORY output_files
set_global_assignment -name VERILOG_INPUT_VERSION SYSTEMVERILOG_2005
set_global_assignment -name QIP_FILE ../hdl_version.qip
set_global_assignment -name SDC_FILE waterfall.sdc
set_global_assignment -name MIN_CORE_JUNCTION_TEMP 0
set_global_assignment -name MAX_CORE_JUNCTION_TEMP 85

# 50 MHz board clock
set_location_assignment PIN_AF14 -to clk
set_instance_assignment -name IO_STANDARD "3.3-V LVTTL" -to clk

# no board pins for these yet: keep the logic, don't use I/O
foreach port {rst avs_read avs_readdatavalid avs_waitrequest avs_address[*] avs_readdata[*]} {
    set_instance_assignment -name VIRTUAL_PIN ON -to $port
}

export_assignments
project_close
puts "create_project: $project.qpf / $project.qsf ready. Open $project.qpf in Quartus and run Processing > Start Compilation."
