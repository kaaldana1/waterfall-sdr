#------------------------------------------------------------------------------
# File        : scripts/localize_cfg.tcl
# Description : Copies a sample_cfg.svh and points every .hex/.mif path in it at
#               the folder the cfg came from, on THIS machine.
#
#   c_version --get-samples and gen_test_vectors.py write absolute paths
#   for the machine that generated them, which do not exist on the PC that runs
#   Quartus and Questa. This rewrites them, keeping only the file names.
#
# Usage
#   Quartus  (from hdl_version/quartus):  quartus_sh -t ../scripts/localize_cfg.tcl ../sim/vectors .
#   Questa   (sim/questa/run.do sources this file and calls the proc)
#   tclsh                                 tclsh scripts/localize_cfg.tcl <cfg_dir> <out_dir>
#
#   <cfg_dir>  folder with sample_cfg.svh + the hex files (../output or sim/vectors)
#   <out_dir>  where the rewritten sample_cfg.svh goes
#------------------------------------------------------------------------------

proc localize_cfg {cfg_dir out_dir} {
    set cfg_dir [file normalize $cfg_dir]
    set src [file join $cfg_dir sample_cfg.svh]
    if {![file exists $src]} {
        error "localize_cfg: $src not found (regenerate the samples or run gen_test_vectors.py)"
    }
    set in [open $src r]
    set text [read $in]
    close $in

    # "<anything>/<name>.hex" or ...\<name>.mif  ->  "<cfg_dir>/<name>.hex"
    regsub -all {"[^"]*[/\\]([^"/\\]+\.(hex|mif))"} $text "\"$cfg_dir/\\1\"" text

    # every file the cfg names should now exist
    foreach {match path} [regexp -all -inline {"([^"]+\.(?:hex|mif))"} $text] {
        if {![file exists $path]} { puts "localize_cfg: WARNING $path does not exist" }
    }
    if {![string match "*SAMPLE_HANN_HEX_FILE*" $text]} {
        puts "localize_cfg: WARNING no SAMPLE_HANN_HEX_FILE in $src (old cfg? regenerate the samples)"
    }

    file mkdir $out_dir
    set dst [file join [file normalize $out_dir] sample_cfg.svh]
    set out [open $dst w]
    puts -nonewline $out "// Localized copy of $src by scripts/localize_cfg.tcl. Do not commit.\n$text"
    close $out
    puts "localize_cfg: wrote $dst (hex files from $cfg_dir)"
    return $dst
}

# run as a script: quartus_sh -t passes its arguments in quartus(args), tclsh in argv.
# Other scripts that only want the proc set localize_cfg_library before sourcing this file.
if {[info exists ::localize_cfg_library]} {
    # sourced as a library: do nothing
} elseif {[info exists ::quartus(args)] && [llength $::quartus(args)] == 2} {
    localize_cfg {*}$::quartus(args)
} elseif {[info exists ::argv0] && [file tail $::argv0] eq [file tail [info script]] && [llength $::argv] == 2} {
    localize_cfg {*}$::argv
}
