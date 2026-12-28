package com.e7.bphelper

import org.json.JSONArray
import org.json.JSONObject

class LocalRecommendationEngine(
    private val metadata: EncoderMetadata,
    private val tfliteEngine: TfliteRecommendEngine,
    private val artifacts: RecommendationArtifacts,
) {
    private val arrayBuilder = InferenceArrayBuilder(metadata)
    private val ranker = CandidateRanker(metadata)
    private val firstPickRecommender = FirstPickRecommender(artifacts)
    private val finalBanRecommender = FinalBanRecommender(
        artifacts = artifacts,
        validHeroes = artifacts.heroAppearanceCounts.keys,
    )
    private val reranker = RecommendationReranker(artifacts)
    // Keep at most one draft's four simulated plans. The handler serializes requests.
    private val tenthPlans = mutableMapOf<DraftRecommendInput, TflitePickResult>()

    private fun resolvePlannedBan(input: DraftRecommendInput): String? {
        val target = input.plannedBan ?: return null
        val allyFirst = input.firstPickTeam == "My Team"
        if (input.planningOrder == null && !(input.userPicks.size == 5 && input.enemyPicks.size == 5)) return null
        val slot = input.enemyPicks.indexOf(target)
        if (slot < 0 || slot == 2 || (allyFirst && slot == 4)) return null
        if (target in input.userPicks || target in input.allyPreban || target in input.enemyPreban) return null
        return target.takeIf { it in artifacts.heroAppearanceCounts && input.enemyPicks.count { hero -> hero == it } == 1 }
    }

    fun recommend(input: DraftRecommendInput): JSONObject {
        val plannedBan = resolvePlannedBan(input)
        if (input.userPicks.size >= 5 && input.enemyPicks.size >= 5) {
            return finalBanRecommender.recommend(
                userTeamPicks = input.userPicks,
                enemyTeamPicks = input.enemyPicks,
                firstPickTeam = input.firstPickTeam,
                allyPreban = input.allyPreban,
                enemyPreban = input.enemyPreban,
                warfareRules = input.warfareRules,
                topK = 4,
                plannedBan = plannedBan,
            )
        }

        val unavailableHeroes = DraftPositionUtils.unavailableHeroesFromDraft(input)
        if (DraftPositionUtils.isFirstPickRecommendationTurn(
                input.firstPickTeam,
                input.userPicks,
                input.enemyPicks,
            )
        ) {
            val firstPickSide = DraftPositionUtils.parseFirstPickSide(input.firstPickTeam)
                ?: return firstPickRecommender.recommend(
                    allyPreban = input.allyPreban,
                    enemyPreban = input.enemyPreban,
                    firstPickSide = "invalid",
                    excludedHeroes = unavailableHeroes,
                    topK = input.topK,
                )
            return firstPickRecommender.recommend(
                allyPreban = input.allyPreban,
                enemyPreban = input.enemyPreban,
                firstPickSide = firstPickSide,
                excludedHeroes = unavailableHeroes,
                topK = input.topK,
            )
        }

        val tensors = arrayBuilder.build(input)
        val simulations = plannedBan?.let {
            arrayBuilder.plannedBanSimulations(
                tensors, it, artifacts.heroAppearanceCounts, artifacts.plannedBanScores[tensors.currentOrder].orEmpty(),
            )
        }.orEmpty()
        val fullWeight = if (plannedBan == null) 0.0 else when (tensors.currentOrder) {
            8 -> 0.20
            9 -> 0.30
            else -> 0.0
        }
        val rawResult = (if (plannedBan != null && input.planningOrder == 10) tenthPlans[input] else null)
            ?: tfliteEngine.predictWithScores(input, tensors, fullWeight, simulations)
        val positionBucket = metadata.positionBucketForId(tensors.currentPositionBucketId)

        if (positionBucket == "1" || rawResult.topHeroes.isEmpty()) {
            return buildPickPayload(
                topHeroes = rawResult.topHeroes,
                rerankerApplied = false,
            )
        }

        val modelScores = rawResult.topHeroes.associate { hero ->
            hero.heroCode to (rawResult.modelScores[hero.heroCode] ?: 0.0)
        }
        val rerankResult = reranker.rerankCandidates(
            candidates = rawResult.topHeroes.map { it.heroCode },
            modelScores = modelScores,
            allyPicks = input.userPicks,
            enemyPicks = input.enemyPicks,
            unavailableHeroes = unavailableHeroes,
            positionBucket = positionBucket,
            firstPickTeam = input.firstPickTeam,
            topK = input.topK,
            plannedBan = plannedBan,
            fullWeight = fullWeight,
        )

        val topHeroes = rerankResult.topHeroes.mapIndexed { index, heroCode ->
            RankedHero(
                heroCode = heroCode,
                rate = rerankResult.topRates.getOrElse(index) { 0.0 },
            )
        }
        val payload = buildPickPayload(
            topHeroes = topHeroes,
            rerankerApplied = rerankResult.usedReranker,
        ).put("planned_ban", plannedBan)
        if (plannedBan == null && input.planningOrder == 10) {
            val plans = mutableMapOf<String, Map<String, Double>>()
            tenthPlans.clear()
            for (target in input.enemyPicks) {
                val plan = input.copy(plannedBan = target, topK = 10)
                if (resolvePlannedBan(plan) == null) continue
                val batch = arrayBuilder.plannedBanSimulations(
                    tensors, target, artifacts.heroAppearanceCounts, artifacts.plannedBanScores[10].orEmpty(),
                )
                if (batch.isEmpty()) return payload
                val result = tfliteEngine.predictWithScores(plan, tensors, simulations = batch)
                tenthPlans[plan] = result
                plans[target] = result.modelScores
            }
            finalBanRecommender.suggestTenthPick(input, plans, reranker)?.let { suggestion ->
                payload.put("suggested_ban", suggestion.ban)
                    .put("suggested_pick", suggestion.pick)
                    .put("suggested_against", suggestion.against)
            }
        } else if (plannedBan == null) {
            finalBanRecommender.suggestPlannedBan(input)?.let { payload.put("suggested_ban", it) }
        }
        return payload
    }

    private fun buildPickPayload(
        topHeroes: List<RankedHero>,
        rerankerApplied: Boolean,
    ): JSONObject {
        val topHeroesArray = JSONArray()
        val topRatesArray = JSONArray()
        topHeroes.forEach { hero ->
            topHeroesArray.put(hero.heroCode)
            topRatesArray.put(hero.rate)
        }
        return JSONObject()
            .put("phase", "pick")
            .put("top_10_heroes", topHeroesArray)
            .put("top_10_rates", topRatesArray)
            .put("reranker_enabled", true)
            .put("reranker_applied", rerankerApplied)
    }
}
