@testset "Cross-Model Benchmark Specs, Unit Translators & I/O" begin
    @testset "Model Tiers & Capabilities" begin
        for s in (
                :IdealMHDTier, :HallMHDTier, :AnisoMHDTier,
                :MultiFluid5MTier, :MultiFluid6MTier, :MultiFluid10MTier,
                :HybridKineticTier, :FullKineticTier, :CoupledTier,
            )
            t = tier_from_symbol(s)
            @test tier_symbol(t) === s
            @test model_capabilities(t) isa ModelCapabilities
        end
        @test_throws ArgumentError tier_from_symbol(:BogusTier)
        @test !model_capabilities(IdealMHDTier()).has_hall
        @test model_capabilities(HallMHDTier()).has_hall
        @test !model_capabilities(HybridKineticTier()).has_charge_separation
        @test model_capabilities(FullKineticTier()).has_charge_separation
    end

    @testset "Canonical Phase 1 & Phase 2 Benchmark Specs" begin
        for cid in (
                :alfven_mhd_1d, :whistler_dispersive_1d, :iaw_landau_1d,
                :pcai_1d, :brio_wu_1d, :gem_reconnection_2d, :forcefree_reconnection_2d,
                :magnetosphere_2d, :orszag_tang_2d, :landau_damping_1d,
                :two_stream_1d, :lunar_wake_2d,
            )
            s_smoke = benchmark_spec(cid; profile = :smoke)
            s_phys = benchmark_spec(cid; profile = :physics)
            @test s_smoke isa AbstractBenchmarkSpec
            @test s_smoke isa AbstractPlasmaProblem
            @test spec_case_id(s_smoke) === cid
            d = spec_to_dict(s_phys)
            s_rt = spec_from_dict(cid, d)
            @test s_rt == s_phys
        end
        @test_throws ArgumentError benchmark_spec(:unknown_case)
        @test_throws ArgumentError CircularAlfvenSpec(; profile = :invalid)
    end

    @testset "Exact Unit Translator Algebraic Invariants" begin
        mu = 25.0
        vac = 0.06
        for (conv, us) in (
                (:fluid_mhd, 1.0),
                (:fluid_twofluid, 1.0),
                (:hybrid_vlasov, 1.0),
                (:lbm, 0.12),
                (:pic_gaussian, 1.0),
                (:hermite, 1.0),
            )
            sc = solver_scales(conv; mi_me = mu, va_over_c = vac, u_scale = us)
            # Check Alfvén speed: vA_code = B / sqrt(mu0 * n * m_i) == sc.U
            vA_code = sc.B / sqrt(sc.mu0_code * sc.n * sc.m_i)
            @test vA_code ≈ sc.U rtol = 1.0e-13

            # Check ion cyclotron frequency:
            # - pic_gaussian: q*B/(m*c)
            # - hermite: q*B/(m*wpe_wce)
            # - fluid/lbm/hybrid_vlasov: q*B/m
            oci = if conv === :pic_gaussian
                sc.q_i * sc.B / (sc.m_i * sc.c_code)
            elseif conv === :hermite
                sc.q_i * sc.B / (sc.m_i * sc.wpe_wce)
            else
                sc.q_i * sc.B / sc.m_i
            end
            @test oci ≈ sc.omega_ci_code rtol = 1.0e-13
            @test oci * sc.T ≈ 1.0 rtol = 1.0e-13

            # Check ion inertial length: d_i = vA / Omega_ci == L
            @test (vA_code / oci) ≈ sc.L rtol = 1.0e-13
            @test sc.di_code ≈ sc.L rtol = 1.0e-13

            # Check v_A / c invariant
            @test (vA_code / sc.c_code) ≈ vac rtol = 1.0e-13

            # Check pressure scale: P = B^2 / mu0
            @test (sc.B^2 / sc.mu0_code) ≈ sc.P rtol = 1.0e-13

            # Check thermal speeds give exact plasma beta: 2 * n * m_s * v_th^2 / P == beta_s
            vthi = thermal_speed_code(sc, 0.25; species = :ion)
            vthe = thermal_speed_code(sc, 0.75; species = :electron)
            @test (2.0 * sc.n * sc.m_i * vthi^2 / sc.P) ≈ 0.25 rtol = 1.0e-13
            @test (2.0 * sc.n * sc.m_e * vthe^2 / sc.P) ≈ 0.75 rtol = 1.0e-13
        end
        @test_throws ArgumentError solver_scales(:unknown_conv)
        @test_throws ArgumentError solver_scales(:lbm; mi_me = -1.0)
    end

    @testset "Shared Pure Geometry & Equilibrium Math" begin
        spec_ms = ScaledMagnetosphere2DSpec()
        B_imf = (0.0, spec_ms.imf_sign, 0.0)
        @test shielded_line_dipole_delta_B(4.0, 2.0, spec_ms.m_dip, B_imf, spec_ms.r_shield_1, spec_ms.r_shield_2) == B_imf
        # Outside r2, B_tot = B_dipole + delta_B == B_imf identically
        x_out, y_out = 20.0, 0.0
        r2_out = x_out^2 + y_out^2
        b0_out = (
            -2.0 * spec_ms.m_dip * x_out * y_out / r2_out^2,
            spec_ms.m_dip * (x_out^2 - y_out^2) / r2_out^2,
            0.0,
        )
        db_out = shielded_line_dipole_delta_B(x_out, y_out, spec_ms.m_dip, B_imf, spec_ms.r_shield_1, spec_ms.r_shield_2)
        @test (b0_out[1] + db_out[1], b0_out[2] + db_out[2], b0_out[3] + db_out[3]) == B_imf

        # Check div(delta_B) = 0 in the shielding transition shell r1 < r < r2
        h = 1.0e-5
        x0, y0 = 9.0, 7.0
        bx_p = shielded_line_dipole_delta_B(x0 + h, y0, spec_ms.m_dip, B_imf, spec_ms.r_shield_1, spec_ms.r_shield_2)[1]
        bx_m = shielded_line_dipole_delta_B(x0 - h, y0, spec_ms.m_dip, B_imf, spec_ms.r_shield_1, spec_ms.r_shield_2)[1]
        by_p = shielded_line_dipole_delta_B(x0, y0 + h, spec_ms.m_dip, B_imf, spec_ms.r_shield_1, spec_ms.r_shield_2)[2]
        by_m = shielded_line_dipole_delta_B(x0, y0 - h, spec_ms.m_dip, B_imf, spec_ms.r_shield_1, spec_ms.r_shield_2)[2]
        @test abs((bx_p - bx_m) / (2h) + (by_p - by_m) / (2h)) < 1.0e-8

        @test magnetosphere_sw_taper(0.0, 0.0, spec_ms.R_mp_di, spec_ms.tanh_width) < 0.01
        @test magnetosphere_sw_taper(10.0, 0.0, spec_ms.R_mp_di, spec_ms.tanh_width) ≈ 0.5
        @test magnetosphere_sw_taper(30.0, 0.0, spec_ms.R_mp_di, spec_ms.tanh_width) > 0.999

        gem = GemReconnectionSpec(; psi0 = 0.0)
        eq0 = harris_sheet_equilibrium(0.0, 0.0, gem)
        eq1 = harris_sheet_equilibrium(0.0, 1.5, gem)
        @test (eq0.pi + eq0.pe + 0.5 * eq0.Bx^2) ≈ (eq1.pi + eq1.pe + 0.5 * eq1.Bx^2) rtol = 1.0e-12

        ff0 = ForceFreeReconnectionSpec(; perturb = 0.0)
        fe0 = force_free_equilibrium(0.0, 0.0, ff0)
        fe1 = force_free_equilibrium(1.3, 0.7, ff0)
        fe2 = force_free_equilibrium(1.3, -0.7, ff0)
        b_tot_sq = ff0.B0^2 + ff0.Bg^2
        @test (fe0.Bx^2 + fe0.By^2 + fe0.Bz^2) ≈ b_tot_sq rtol = 1.0e-13
        @test (fe1.Bx^2 + fe1.By^2 + fe1.Bz^2) ≈ b_tot_sq rtol = 1.0e-13
        @test fe1.Bx ≈ -fe2.Bx rtol = 1.0e-13
        @test fe0.Bz ≈ sqrt(b_tot_sq) rtol = 1.0e-13
        @test fe0.n == ff0.n0 && fe1.n == ff0.n0
        d_ff = 1.0e-6
        dbz_dy = (force_free_equilibrium(1.3, 0.7 + d_ff, ff0).Bz0 - force_free_equilibrium(1.3, 0.7 - d_ff, ff0).Bz0) / (2 * d_ff)
        dbx_dy = (force_free_equilibrium(1.3, 0.7 + d_ff, ff0).Bx - force_free_equilibrium(1.3, 0.7 - d_ff, ff0).Bx) / (2 * d_ff)
        @test fe1.Jx ≈ dbz_dy rtol = 1.0e-7
        @test fe1.Jz ≈ -dbx_dy rtol = 1.0e-7
        ff_p = ForceFreeReconnectionSpec()
        dbx_dx = (force_free_equilibrium(1.3 + d_ff, 0.7, ff_p).Bx - force_free_equilibrium(1.3 - d_ff, 0.7, ff_p).Bx) / (2 * d_ff)
        dby_dy = (force_free_equilibrium(1.3, 0.7 + d_ff, ff_p).By - force_free_equilibrium(1.3, 0.7 - d_ff, ff_p).By) / (2 * d_ff)
        @test abs(dbx_dx + dby_dy) < 1.0e-8

        ot = OrszagTang2DSpec()
        ot_pt = orszag_tang_ic(1.3, 2.7, ot)
        @test ot_pt.n == 1.0
        @test ot_pt.Bz == ot.B_guide
        @test ot_pt.p ≈ 0.5 * (ot.beta_i + ot.beta_e)
        d_ot = 1.0e-5
        dbx = (orszag_tang_ic(1.3 + d_ot, 2.7, ot).Bx - orszag_tang_ic(1.3 - d_ot, 2.7, ot).Bx) / (2 * d_ot)
        dby = (orszag_tang_ic(1.3, 2.7 + d_ot, ot).By - orszag_tang_ic(1.3, 2.7 - d_ot, ot).By) / (2 * d_ot)
        @test abs(dbx + dby) < 1.0e-9
        dby_dx = (orszag_tang_ic(1.3 + d_ot, 2.7, ot).By - orszag_tang_ic(1.3 - d_ot, 2.7, ot).By) / (2 * d_ot)
        dbx_dy = (orszag_tang_ic(1.3, 2.7 + d_ot, ot).Bx - orszag_tang_ic(1.3, 2.7 - d_ot, ot).Bx) / (2 * d_ot)
        @test ot_pt.Jz ≈ (dby_dx - dbx_dy) rtol = 1.0e-8

        lw = LunarWake2DSpec()
        lw_in = lunar_wake_ic(0.0, 0.0, lw)
        lw_out = lunar_wake_ic(-2.0, 0.0, lw)
        @test lw_in.in_body && lw_in.n == lw.rho_body_frac && lw_in.ux == 0.0
        @test !lw_out.in_body && lw_out.n == 1.0 && lw_out.ux == lw.u_sw && lw_out.By == lw.B_imf_y
    end

    @testset "BenchmarkResult Round-Trip & Legacy Snapshot Import" begin
        mktempdir() do tmp
            # 2D result with NaN metric & timeseries
            res2d = BenchmarkResult(;
                case_id = :magnetosphere_2d,
                profile = :smoke,
                solver = "LingXiaoFluid.jl",
                model = "mhd_ideal",
                tier = :IdealMHDTier,
                params = Dict{String, Any}("nx" => 4, "ny" => 3, "dx_di" => 1.0),
                coords = Dict("x" => [0.0, 1.0, 2.0, 3.0], "y" => [-1.0, 0.0, 1.0]),
                fields = Dict{String, Array{Float64}}(
                    "ni" => reshape(collect(1.0:12.0), 4, 3),
                    "bz" => zeros(4, 3),
                ),
                timeseries = Dict("step" => [0.0, 10.0], "t" => [0.0, 1.44], "max_ni" => [1.0, 2.5]),
                metrics = Dict("max_ni" => 2.5, "x_bs" => NaN),
            )
            d2 = joinpath(tmp, "res2d")
            write_benchmark_result(d2, res2d)
            rd2 = read_benchmark_result(d2)
            @test rd2.case_id === :magnetosphere_2d
            @test rd2.profile === :smoke
            @test rd2.tier === :IdealMHDTier
            @test rd2.coords["x"] == res2d.coords["x"]
            @test rd2.fields["ni"] == res2d.fields["ni"]
            @test rd2.timeseries["t"] == res2d.timeseries["t"]
            @test rd2.metrics["max_ni"] ≈ 2.5
            @test isnan(rd2.metrics["x_bs"])

            # 0D timeseries-only result
            res0d = BenchmarkResult(;
                case_id = :pcai_1d,
                profile = :smoke,
                solver = "LingXiaoPIC.jl",
                model = "hybrid",
                tier = :HybridKineticTier,
                timeseries = Dict("t" => [0.0, 1.0], "W_Bperp" => [1.0e-4, 2.0e-4]),
                metrics = Dict("gamma" => 0.16),
            )
            d0 = joinpath(tmp, "res0d")
            write_benchmark_result(d0, res0d)
            rd0 = read_benchmark_result(d0)
            @test isempty(rd0.fields) && isempty(rd0.coords)
            @test rd0.timeseries["W_Bperp"] ≈ [1.0e-4, 2.0e-4]

            # Legacy magnetosphere snapshot import
            nx, ny = 6, 4
            snap_path = joinpath(tmp, "snapshot_test_case.bin")
            csv_path = joinpath(tmp, "timeseries_test_case.csv")
            open(snap_path, "w") do io
                write(io, Float64(nx), Float64(ny), -5.0, 5.0, -3.0, 3.0, 3.2, 5.6)
                for k in 1:10
                    write(io, fill(Float64(k), nx, ny))
                end
            end
            open(csv_path, "w") do io
                println(io, "step,t,wall_s")
                println(io, "100,11.52,1.25")
            end
            imp = import_legacy_magnetosphere_snapshot(
                snap_path; solver = "LingXiaoFluid.jl", model = "test_case", tier = :IdealMHDTier,
            )
            @test imp.case_id === :magnetosphere_2d
            @test size(imp.fields["ni"]) == (nx, ny)
            @test imp.fields["ni"][1, 1] == 1.0
            @test imp.fields["ez"][1, 1] == 10.0
            @test imp.metrics["t_final_wci"] ≈ 11.52
            @test imp.metrics["wall_s"] ≈ 1.25
        end
    end
end
