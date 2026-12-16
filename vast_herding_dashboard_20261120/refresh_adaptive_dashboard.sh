#!/bin/bash
# Publish verified exports to the existing local Streamlit app after a collection.
set -euo pipefail

source_root=$(cd "$(dirname "$0")/.." && pwd)
live_root=${DAPHNA_DASHBOARD_ROOT:-"$HOME/.codex/worktrees/cifar100-herding-20261119/daphna_lab"}
app=vast_herding_dashboard_20261120
study=matched_research/omega_search/adaptive_coverage
if [[ ! -f "$live_root/$app/app.py" ]]; then
    echo "Missing dashboard at $live_root/$app/app.py" >&2
    exit 1
fi
cd "$source_root"
changed=false
if [[ -s "$app/classifier_scores.csv" ]]; then
    for module in classifier_comparison.py classifier_tab.py; do
        if ! cmp -s "$app/$module" "$live_root/$app/$module"; then changed=true; fi
    done
    rsync -aR "$app"/{classifier_comparison.py,classifier_tab.py,CLASSIFIER_COMPARISON.md,classifier_scores.csv,classifier_imagenet50_extension.csv,classifier_random_byol.csv} "$live_root/"
fi
if [[ -s "$app/dec12_scores.csv" ]]; then
    for module in dec12_comparison.py dec12_tab.py; do
        if ! cmp -s "$app/$module" "$live_root/$app/$module"; then changed=true; fi
    done
    rsync -aR "$app"/{dec12_comparison.py,dec12_tab.py,dec12_scores.csv,dec12_selection.csv} "$live_root/"
fi
for module in adaptive_coverage.py omega_study.py covherding.py covherding_sync.py covherding_followup.py transfer_panel.py radius_panel.py noise_panel.py conflict_panel.py balance_panel.py direction_panel.py training_radius_panel.py target_panel.py evidence_panel.py vote_panel.py angular_panel.py supported_panel.py consensus_panel.py cover_chance_panel.py scarce_panel.py mass_panel.py peer_panel.py chance_weight_panel.py revisit_panel.py coverherding_ablation.py coverherding_ablation_tab.py covherding_archive.py graph_variance.py recent_acquisitions.py npc_paired_trials.py; do
    if ! cmp -s "$app/$module" "$live_root/$app/$module"; then changed=true; fi
done
rsync -aR "$app"/{adaptive_coverage.py,omega_study.py,covherding.py,covherding_sync.py,covherding_followup.py,transfer_panel.py,radius_panel.py,noise_panel.py,conflict_panel.py,balance_panel.py,direction_panel.py,training_radius_panel.py,target_panel.py,evidence_panel.py,vote_panel.py,angular_panel.py,supported_panel.py,consensus_panel.py,cover_chance_panel.py,scarce_panel.py,mass_panel.py,peer_panel.py,chance_weight_panel.py,revisit_panel.py,coverherding_ablation.py,coverherding_ablation_tab.py,COVERHERDING_ABLATION.md,covherding_archive.py,graph_variance.py,recent_acquisitions.py,npc_paired_trials.py,NPC_PAIRED_METHODS.md,COVHERDING.md,COVHERDING_ARCHIVE.md,COVHERDING_BASIC.md,ALL_LABEL_*.md,OMEGA_*_METHODS.md} "$live_root/"
rsync -aR matched_research/omega_search/cov_weight_20261215/controls/{tasks.json,collect.py} "$live_root/"
for scores in matched_research/omega_search/cov085_20261215/{basic,accuracy}.csv \
    matched_research/omega_search/{adaptive_coverage/published_uherding,graph_variance_weight_20261211/released_controls,classifier_grid_20261212/npc}/accuracy.csv \
    matched_research/omega_search/cov_weight_20261215/{accuracy,archive_native,confirmation,discount,unseen,closer,component,locked,locked_scores,conflict_panel,conflict_heads,majority,switch_repeats,owners,mechanism,reach,reach_five,transfer_extra,transfer_summary,peer_grid,noise_comparison,noise_mlp,relative_grid,gap_repeat,support_mass_raw,support_mass_mlp,head_check,advantage_raw,represented_raw,represented_mlp,graph_vote_raw,beat_random_raw,direction_raw,direction_anchor_raw,direction_valid_raw,direction_intervals,direction_pool_raw,direction_mlp,direction_parts_raw,direction_papers,direction_local_raw,pool_radius_raw,pool_radius_lock,mix_raw,mix_lock,discount_sweep_raw,discount_lock,immediate_raw,immediate_lock,immediate_intervals,immediate_pc,immediate_val,moved_raw,moved_lock,density_raw,density_lock,fixed_noise,fixed_noise_raw,immediate_pool,immediate_mlp,cv_trials,cv_mlp,cv_validation,cv_volume_validation,match_trials,match_validation,direct_trials,pending_trials,pending_extension,pending_mlp,pending_ci,pending_stop,pending_stop_net,evidence_pilot_trials,evidence_blend_trials,evidence_extend_trials,evidence_extra_trials,evidence_hold_trials,evidence_noisy_trials,evidence_mlp,evidence_blend_mlp,evidence_noise_mlp,evidence_noise_product,evidence_direct_trials,evidence_product_trials,evidence_hold_mlp,evidence_intervals,evidence_validation,vote_trials,vote_validation,vote_mlp,vote_diagnostic,vote_pc65,vote_repeat,vote_online,vote_online_mlp,vote_intervals,vote_other,angular_trials,angular_extra_trials,angular_mlp,angular_intervals,supported_trials,supported_extra_trials,supported_mlp,consensus_trials,consensus_readouts,consensus_lock,cover_chance_trials,ball_repair_trials,cover_chance_mlp,chance_transfer_trials,chance_intervals,half_pool_trials,overlap_parts_trials,overlap_parts_mlp,scarce_trials,scarce_mlp,class_pair_trials,class_pair_mlp,noisy_share_trials,noisy_share_mlp,noisy_share_audit,noisy_pair_trials,noisy_pair_mlp,mass_balance_trials,mass_balance_mlp,mass_shrink_lock,mass_shrink_trials,mass_shrink_mlp,mass_intervals,mass_half_trials,mass_direct_trials,mass_means_trials,redundancy_trials,mass_subsets_curves,resolved_trials,resolved_mlp,endpoint_trials,endpoint_mlp,noisy_endpoint_trials,noisy_endpoint_mlp,noisy_endpoint_npc,temporal_trials,temporal_mlp,temporal_profile,noisy_temporal_trials,noisy_temporal_mlp,peer_diversity_trials,peer_diversity_intervals,peer_diversity_mlp,peer_direct_trials,route_weight_trials,route_direct_trials,path_control_trials,available_trials,available_mix_trials,available_repeat_summary,available_mlp,available_published_replay,available_diagnosis,two_chances_trials,two_chances_mlp,ball_share_trials,margin_shape_trials,margin_shape_mlp,view_split_trials,split_transfer_trials,view_split_mlp,view_split_intervals,view_split_family,view_split_pool_trials,view_average_trials,view_metric_trials,view_volume_trials,view_volume_mlp,view_intervals,view_family,view_pools_trials,pair_mix_trials,pair_mix_lock,class_rank_trials,class_rank_mlp,class_rank_composition,class_rank_intervals,rank_source_trials,noisy_class_rank_trials,noisy_class_rank_mlp,revisit_trials,revisit_mlp,limit_trials,limit_mlp,guard_trials,guard_mlp,guard_conflict,scale_validation,scale_grid,fine_mlp,transfer_radius,transfer_intervals,transfer_mlp,fermat_grid,mutual_mlp,mutual_intervals,mutpool_results,pool_results,nearest_cpu,coherence_cpu,two_retest,two_half_retest,region_fallback_retest,spread,spread_cpu,spread_uncertainty,spread_geometry,locked_u,cpu_pairs,released,peer,human_cpu,npc_return,radius_compare,vote_check_byol,vote_check_simclr,vote_check_imagenet50}.csv; do
    if [[ -s "$scores" ]]; then rsync -aR "$scores" "$live_root/"; fi
done
rsync -aR matched_research/omega_search/SHORTLIST_20261211.md "$live_root/"
for study_file in matched_research/omega_search/{shared_replacements_20261212/original,shared_threshold_20261212,neighbor_signal_20261212,chance_margin_20261212,prototype_regret_20261212,coverage_margin_20261212,spectral_start_20261212,co_coverage_20261212,matched_radius_20261212,radius_winners_20261212,kernel_deficit_20261212,selection_pilot_20261212,inverse_dimension_20261212,learned_ball_gaussian_20261212,provisional_agreement_20261212,provisional_agreement_20261212/confirmation,npc_region_agreement_20261212,agreement_common_classifier_20261212,directional_label_weight_20261212,directional_label_weight_20261212/fresh_simclr,local_learning_progress_20261212/fresh_simclr,transfer_uncertainty_20261212/fresh_simclr,semantic_task_error_20261212/{cifar,stl},hierarchy_coverage_20261212/{simclr,imagenet50,local_cifar},peer_margin_20261212/{original,fresh_simclr}}/paired.csv matched_research/omega_search/local_learning_progress_20261212/acquisition_pairs.csv; do
    if [[ -s "$study_file" ]]; then rsync -aR "$study_file" "$live_root/"; fi
done
prototype_pairs=matched_research/omega_search/prototype_asymmetric_20261211/overview.csv
if [[ -f "$prototype_pairs" ]]; then rsync -aR "$prototype_pairs" "$live_root/"; fi
fresh_proto=matched_research/omega_search/prototype_asymmetric_20261211/fresh_simclr/paired.csv
if [[ -f "$fresh_proto" ]]; then rsync -aR "$fresh_proto" "$live_root/"; fi
for bank in cifar stl; do
    pairs=matched_research/omega_search/relative_density_weight_20261212/"$bank"/paired.csv
    if [[ -f "$pairs" ]]; then rsync -aR "$pairs" "$live_root/"; fi
done
rsync -a --include='*/' --include='*.csv' --include='PROTOCOL.md' --include='graphs.json' --include='geometry.json' --exclude='*' "$study/" "$live_root/$study/"
new_study=matched_research/omega_search/local_ball_20261211
if [[ -f "$new_study/candidate_accuracy.csv" && -f "$new_study/candidate_screen.csv" ]]; then
    rsync -aR "$new_study"/{candidate_accuracy,candidate_screen}.csv "$live_root/"
fi
if [[ -f "$new_study/curve_readout.csv" ]]; then
    rsync -aR "$new_study/curve_readout.csv" "$live_root/"
fi
if [[ -f "$new_study/simclr_intervals.csv" ]]; then
    rsync -aR "$new_study/simclr_intervals.csv" "$live_root/"
fi
families=matched_research/omega_search/balanced_coverage_20261211
if [[ -f "$families/family_ceiling.csv" && -f "$families/family_conditions.csv" ]]; then
    rsync -aR "$families"/{family_ceiling,family_conditions}.csv "$live_root/"
fi
if [[ -f "$families/pilot_accuracy.csv" ]]; then
    rsync -aR "$families/pilot_accuracy.csv" "$live_root/"
fi
if [[ -f "$families/pilot_nearest.csv" ]]; then
    rsync -aR "$families/pilot_nearest.csv" "$live_root/"
fi
barlow_study=matched_research/omega_search/barlow_symmetric_confirmation_20261211
for csv in early_nn early_mlp gate; do
    if [[ -f "$barlow_study/$csv.csv" ]]; then
        rsync -aR "$barlow_study/$csv.csv" "$live_root/"
    fi
done
for prospective in simclr_curvature_confirmation_20261211 anchor_regret_20261211 local_margin_20261211; do
    paired="matched_research/omega_search/$prospective/paired.csv"
    if [[ -f "$paired" ]]; then rsync -aR "$paired" "$live_root/"; fi
done
density=matched_research/omega_search/imagenet50_density_confirmation_20261211
consensus=matched_research/omega_search/consensus_target_20261211/imagenet50
for item in exploratory_nn.csv exploratory_clean_bootstrap.csv validation_summary.csv validation_nn.csv paper_summary.csv paper_nn.csv paper_all_summary.csv paper_all_nn.csv; do
    if [[ -f "$consensus/$item" ]]; then rsync -aR "$consensus/$item" "$live_root/"; fi
done
for item in graph_variance_weight_20261211/archive_ceiling.csv prototype_stl10_20261211/bootstrap.csv prototype_maxherding_20261211/confirmation/{availability,test_image_intervals}.csv neighborhood_js_20261211/{summary,individual_pairs}.csv consensus_1nn_confirmation_20261211/{summary,intervals,paired}.csv {consensus_probcover_fixed_20261211,degree_preserving_probcover_20261211,npc_two_masks_20261211,prototype_transfer_20261211,prototype_transfer_20261211/confirmation,prototype_transfer_20261211/expanded,prototype_class_support_20261211,prototype_maxherding_20261211,prototype_maxherding_20261211/confirmation,prototype_common_head_20261211,prototype_common_head_20261211/confirmation,prototype_diffusion_control_20261211,prototype_fresh_draws_20261211,prototype_update_omega_20261211,prototype_boundary_omega_20261211,prototype_loo_metric_20261211,graph_variance_weight_20261211}/{summary,paired}.csv tinyimagenet_consensus_20261211/{full,geometry}_{summary,paired}.csv prototype_stl10_20261211/{screen,all}_{summary,paired}.csv; do
    source_file="matched_research/omega_search/$item"
    if [[ -f "$source_file" ]]; then rsync -aR "$source_file" "$live_root/"; fi
done
for dir in local_simclr portable_full portable_stl {unit_directions,local_posterior}/{local_simclr,portable_stl}; do
    for name in nearest accuracy native u_nearest u_native intervals; do
        portable="matched_research/omega_search/graph_variance_weight_20261211/$dir/$name.csv"
        if [[ -f "$portable" ]]; then rsync -aR "$portable" "$live_root/"; fi
    done
done
for bank in byol simclr imagenet50; do
    for item in residual_metric_herding_20261211/"$bank"/{paired,native_paired}.csv nearest_rival_coverage_20261211/"$bank"/{one_nn,mlp}_{summary,paired}.csv consensus_degree_check_20261211/"$bank"/{paired_nearest,accuracy}.csv; do
        source_file="matched_research/omega_search/$item"
        if [[ -f "$source_file" ]]; then rsync -aR "$source_file" "$live_root/"; fi
    done
    for metric_file in accuracy.csv nearest.csv; do
        source_file="matched_research/omega_search/consensus_probcover_20261211/$bank/$metric_file"
        if [[ -f "$source_file" ]]; then rsync -aR "$source_file" "$live_root/"; fi
    done
done
for geometry_study in consensus_target_20261211 backup_coverage_20261211; do
    for bank in byol simclr imagenet50; do
        scores="matched_research/omega_search/$geometry_study/$bank/accuracy.csv"
        if [[ -f "$scores" ]]; then rsync -aR "$scores" "$live_root/"; fi
    done
done
if [[ -f "$density/accuracy_stage1.csv" && -f "$density/summary_stage1.csv" ]]; then
    rsync -aR "$density"/{accuracy_stage1,summary_stage1}.csv "$live_root/"
fi

if ! /usr/bin/grep -Fq 'url_path="covherding"' "$live_root/$app/app.py"; then
    patch --forward --batch -d "$live_root" -p1 < "$source_root/$app/covherding_navigation.patch"
    changed=true
fi

if ! /usr/bin/grep -Fq 'url_path="coverherding-ablation"' "$live_root/$app/app.py"; then
    patch --forward --batch -d "$live_root" -p1 < "$source_root/$app/coverherding_ablation_navigation.patch"
    changed=true
fi
if [[ -s "$app/dec12_scores.csv" ]] && ! /usr/bin/grep -Fq 'url_path="12-12-temp"' "$live_root/$app/app.py"; then
    patch --forward --batch -d "$live_root" -p1 < "$source_root/$app/dec12_navigation.patch"
    changed=true
fi

if [[ -s "$app/classifier_scores.csv" ]] && ! /usr/bin/grep -Fq 'url_path="classifier-comparison"' "$live_root/$app/app.py"; then
    patch --forward --batch -d "$live_root" -p1 < "$source_root/$app/classifier_navigation.patch"
    changed=true
fi

if /usr/bin/grep -Fq 'st.Page("classifier_tab.py", title="Classifier comparison",' "$live_root/$app/app.py"; then
    patch --forward --batch -d "$live_root" -p1 < "$source_root/$app/rename_classifier.patch"
    changed=true
fi

five=matched_research/omega_search/five_nn_20261215
if [[ -s "$five/imagenet50.csv" && -s "$basic" ]]; then
    for module in five_nn.py five_nn_tab.py; do
        if ! cmp -s "$app/$module" "$live_root/$app/$module"; then changed=true; fi
    done
    rsync -aR "$app"/{five_nn.py,five_nn_tab.py} "$five"/{byol,simclr,imagenet50}.csv "$live_root/"
    if ! /usr/bin/grep -Fq 'url_path="five-nn"' "$live_root/$app/app.py"; then
        patch --forward --batch -d "$live_root" -p1 < "$source_root/$app/five_nn_navigation.patch"
        changed=true
    fi
fi

if [[ -s "$app/dec13_scores.csv" ]]; then
    for module in dec13_comparison.py dec13_tab.py dec13_transfer.py dec13_radius.py; do
        if ! cmp -s "$app/$module" "$live_root/$app/$module"; then changed=true; fi
    done
    rsync -aR "$app"/{dec13_comparison.py,dec13_tab.py,dec13_scores.csv,dec13_transfer.py,dec13_transfer.csv,dec13_radius.py,dec13_radius_grid.csv,dec13_radius_pairs.csv,dec13_radius_repeats.csv} "$live_root/"
    if ! /usr/bin/grep -Fq 'url_path="4-methods-13-12"' "$live_root/$app/app.py"; then
        patch --forward --batch -d "$live_root" -p1 < "$source_root/$app/dec13_navigation.patch"
        changed=true
    fi
fi

if [[ -s "$app/acquisition_review.csv" ]]; then
    for module in acquisition_review.py acquisition_review_tab.py; do
        if ! cmp -s "$app/$module" "$live_root/$app/$module"; then changed=true; fi
    done
    rsync -aR "$app"/{acquisition_review.py,acquisition_review_tab.py,acquisition_review.csv} "$live_root/"
    if ! /usr/bin/grep -Fq 'url_path="acquisition-results"' "$live_root/$app/app.py"; then
        patch --forward --batch -d "$live_root" -p1 < "$source_root/$app/acquisition_review_navigation.patch"
        changed=true
    fi
fi

if [[ -s "$app/prototype_regret.csv" ]]; then
    for module in prototype_regret.py prototype_regret_tab.py; do
        if ! cmp -s "$app/$module" "$live_root/$app/$module"; then changed=true; fi
    done
    rsync -aR "$app"/{prototype_regret.py,prototype_regret_tab.py,prototype_regret.csv,PROTOTYPE_REGRET.md} "$live_root/"
    if ! /usr/bin/grep -Fq 'url_path="prototype-regret"' "$live_root/$app/app.py"; then
        patch --forward --batch -d "$live_root" -p1 < "$source_root/$app/prototype_regret_navigation.patch"
        changed=true
    fi
fi

if [[ "$changed" == true ]] || ! curl --noproxy '*' -fsS --max-time 3 http://127.0.0.1:18510/_stcore/health >/dev/null; then
    service=local.daphna.herding-dashboard-18510
    target="gui/$(id -u)/$service"
    if launchctl print "$target" >/dev/null 2>&1; then
        launchctl kickstart -k "$target"
    else
        launchctl submit -l "$service" -o /private/tmp/daphna-herding-dashboard-18510.stdout.log \
            -e /private/tmp/daphna-herding-dashboard-18510.stderr.log -- \
            "$HOME/miniconda3/bin/python" -m streamlit run "$live_root/$app/app.py" \
            --server.address 127.0.0.1 --server.port 18510 --server.headless true \
            --server.enableStaticServing true --server.fileWatcherType none
    fi
fi
for attempt in {1..60}; do
    if curl --noproxy '*' -fs --max-time 2 http://127.0.0.1:18510/_stcore/health; then
        echo
        exit 0
    fi
    sleep 1
done
echo "Streamlit did not return a healthy status on port 18510" >&2
exit 1
