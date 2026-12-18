# Base file for Julia functions. For backend-specific functionality, see the extension files, e.g. `julia_helper_ext_cuda.jl`.

export to_gpuarray, launch_kernel, synchronize_gpu, metal_kernel_finished, metal_gpu_time_ms

# GPU timing events recorded directly around a kernel launch, specialized in the backend extension files.
# By default (backends without timing events), there are no events.
create_timing_events(backend) = (nothing, nothing)
record_timing_event(::Nothing) = nothing

# NumPy dtype names of the Julia element types that NumPy can hold. NumPy has no dtype for some others, such as
# BFloat16, and turns those into arrays of Python objects, converting element by element. `host_array` converts such
# arrays in Julia instead, which is fast.
const numpy_dtypes = Dict{DataType,String}(
    Float16 => "float16", Float32 => "float32", Float64 => "float64",
    Int8 => "int8", Int16 => "int16", Int32 => "int32", Int64 => "int64",
    UInt8 => "uint8", UInt16 => "uint16", UInt32 => "uint32", UInt64 => "uint64",
    Bool => "bool", ComplexF32 => "complex64", ComplexF64 => "complex128",
)
const numpy_eltypes = Dict{String,DataType}(name => T for (T, name) in numpy_dtypes)

# The NumPy dtype name for the elements of `a`, or "float32" if NumPy has none (e.g. BFloat16).
numpy_dtype(a) = get(numpy_dtypes, eltype(a), "float32")

# A host `Array` copy of `a` (on the host or a device) with element type `dtype` (a NumPy dtype name), by default the
# NumPy dtype of `a` (see `numpy_dtype`). NumPy can read the result directly, without converting element by element.
function host_array(a, dtype=nothing)
    T = get(numpy_eltypes, something(dtype, numpy_dtype(a)), Float32)
    host = Array(a)
    return eltype(host) === T ? host : convert(Array{T}, host)
end

# Copy the host array `src` into the device array `dest`, in place.
copy_to_device(dest, src) = (copyto!(dest, Array(src)); nothing)

function to_gpuarray(a)
    # ensure we have a separate copy to avoid unintended side effects; for arrays, the conversion to a GPU array
    # already copies, while a deepcopy of a view would needlessly copy its entire parent array
    # (on the CPU backend, `Array(a)` returns `a` itself for an `Array`, in which case it is copied explicitly)
    isa(a, AbstractArray) || return deepcopy(a)
    b = arraytype(a)
    return b === a ? deepcopy(a) : b
end

# Tunable parameters are passed to the kernel as `Val` arguments, which can hold numbers, Symbols and types, but not
# strings. A string value (e.g. from `tune_params = {"T": ["Float16", "BFloat16"]}`) is therefore converted:
# - if it names a Julia type, to that type, looked up in the module of the kernel (which has the kernel's `using`
#   statements), then in Main, then among the loaded packages (for qualified names such as "BFloat16s.BFloat16");
# - otherwise to a Symbol, e.g. "fast" to `:fast`, which the kernel can compare with `F === :fast`.
# This is how KernelTuner.jl passes Julia types through Kernel Tuner. The results are cached per kernel module, weakly,
# so that the cache does not keep the modules of earlier kernels alive.
const resolved_param_values = WeakKeyDict{Module,Dict{String,Any}}()

param_value(::Module, value) = value
function param_value(mod::Module, value::AbstractString)
    resolved = get!(() -> Dict{String,Any}(), resolved_param_values, mod)
    return get!(() -> resolve_param_value(mod, String(value)), resolved, String(value))
end

function resolve_param_value(mod::Module, value::String)
    expr = Meta.parse(value; raise=false)
    for m in (mod, Main)
        resolved = resolve_type_name(m, expr)
        resolved isa Type && return resolved
    end
    return Symbol(value)
end

# The value that a type expression such as `Float16`, `BFloat16s.BFloat16` or `Complex{Float32}` refers to in `mod`,
# or `nothing`. Only names, qualified names and type parameters are resolved: nothing is evaluated.
function resolve_type_name(mod::Module, expr)
    if expr isa Symbol
        isdefined(mod, expr) && return getproperty(mod, expr)
        for (id, m) in Base.loaded_modules   # a package that is loaded, but not imported into `mod`
            id.name == String(expr) && return m
        end
        return nothing
    elseif expr isa Expr && expr.head === :. && length(expr.args) == 2 && expr.args[2] isa QuoteNode
        parent = resolve_type_name(mod, expr.args[1])
        name = expr.args[2].value
        return parent isa Module && isdefined(parent, name) ? getproperty(parent, name) : nothing
    elseif expr isa Expr && expr.head === :curly
        parts = map(e -> e isa Union{Symbol,Expr} ? resolve_type_name(mod, e) : e, expr.args)
        any(isnothing, parts) && return nothing
        return try
            first(parts){parts[2:end]...}
        catch
            nothing
        end
    end
    return expr isa Union{Number,Bool} ? expr : nothing   # literal type parameters, e.g. the 2 in Array{Float32,2}
end

function launch_kernel(kernel, args::Tuple, params::Tuple, ndrange::Tuple, workgroupsize::Tuple, shmem::Int, use_metal_buffer::Bool)
    launch_time = Inf
    launch_time_start = nothing
    start_evt = nothing
    end_evt = nothing
    # Check if this is a KernelAbstractions kernel
    if isdefined(Main, :KernelAbstractions) && kt_julia_backend !== nothing && applicable(kernel, kt_julia_backend, workgroupsize)
        configured_kernel = kernel(kt_julia_backend, workgroupsize)
        # Launch kernel asynchronously
        mktemp() do tmppath, _
            open(tmppath, "w") do tmpio
                # kernel errors are printed to stdout, capture them
                redirect_stdout(tmpio) do
                    try
                        val_params = Val.(param_value.(Ref(parentmodule(kernel)), params))  # convert parameters to Val types for kernel invocation
                        start_evt, end_evt = create_timing_events(kt_julia_backend)
                        # Record the timing events directly around the launch, so that host-side work before the
                        # launch is not measured as GPU time. The GC is disabled meanwhile, as a GC pause between
                        # recording the start event and launching would otherwise be measured as GPU time.
                        gc_was_enabled = GC.enable(false)
                        try
                            launch_time_start = time_ns()
                            record_timing_event(start_evt)
                            if use_metal_buffer
                                # record the command buffers of this launch, used for GPU timing (see julia_helper_ext_metal.jl)
                                metal_launch_recorded(() -> configured_kernel(args..., val_params...; ndrange=ndrange))
                            else
                                configured_kernel(args..., val_params...; ndrange=ndrange)  # launch the kernel (async)
                            end
                            record_timing_event(end_evt)
                            launch_time = float((time_ns() - launch_time_start) / 1e6) # convert to milliseconds
                        finally
                            GC.enable(gc_was_enabled)
                        end
                        # Note: kernel launch is asynchronous
                        # Synchronization and event recording is handled by the Python backend
                    catch e
                        e isa InterruptException && rethrow()  # Ctrl-C: Kernel Tuner stops tuning (see `util.is_interrupt`)
                        redirect_stdout(stdout) # restore stdout
                        close(tmpio)
                        stdout_output = read(tmppath, String)
                        print("Kernel stdout during exception:\n", stdout_output)
                        # Rethrow the exception to be caught outside
                        throw(stdout_output * "\n" * sprint(showerror, e, catch_backtrace()))
                    end
                end
            end
            # # print any stdout output from the kernel (for debugging only, disabled for performance)
            # print(read(tmppath, String))
        end
    else
        error("Only KernelAbstractions kernels are supported.")
    end
    # return the launch time and the GPU timing events (if any), which are used by the observer in the Python backend
    return launch_time, launch_time_start, start_evt, end_evt
end

function synchronize_gpu(launch_time_start)
    Main.KernelAbstractions.synchronize(kt_julia_backend)
    if launch_time_start === nothing
        return nothing
    end
    return float((time_ns() - launch_time_start) / 1e6)
end
