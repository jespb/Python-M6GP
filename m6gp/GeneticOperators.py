from .Individual import Individual
from .Node import Node

# 
# By using this file, you are agreeing to this product's EULA
#
# This product can be obtained in https://github.com/jespb/Python-M6GP
#
# Copyright ©2023-2025 J. E. Batista
#


def tournament(rng, population,n):
	'''
	Selects "n" Individuals from the population and return a 
	single Individual.

	Parameters:
	population (list): A list of Individuals, sorted from best to worse
	(NSGA-II crowded-comparison order: rank, then crowding distance).
	'''
	candidates = [rng.randint(0,len(population)-1) for i in range(n)]
	return population[min(candidates)]

def dominates(a, b):
	'''
	Pareto dominance (all fitnesses are maximised): "a" is no worse than "b" in
	every objective and strictly better in at least one.
	'''
	better = False
	for fa, fb in zip(a.fitness, b.fitness):
		if fa < fb:
			return False
		if fa > fb:
			better = True
	return better


def nonDominatedSort(population):
	'''
	Fast non-dominated sorting (Deb et al., 2002). Sets "rank" (0 = first front)
	on every Individual and returns the list of fronts.
	'''
	n = len(population)
	dominated = [[] for _ in range(n)]  # indices dominated by p
	count = [0]*n                       # number of individuals dominating p
	fronts = [[]]
	for p in range(n):
		for q in range(n):
			if dominates(population[p], population[q]):
				dominated[p].append(q)
			elif dominates(population[q], population[p]):
				count[p] += 1
		if count[p] == 0:
			fronts[0].append(p)

	i = 0
	while fronts[i]:
		nxt = []
		for p in fronts[i]:
			for q in dominated[p]:
				count[q] -= 1
				if count[q] == 0:
					nxt.append(q)
		fronts.append(nxt)
		i += 1
	fronts.pop()

	ret = []
	for rank, front in enumerate(fronts):
		for p in front:
			population[p].rank = rank
		ret.append([population[p] for p in front])
	return ret


def setCrowdingDistance(front):
	'''
	NSGA-II crowding distance within one front: boundary solutions get infinity,
	the others the normalised distance between their neighbours, summed over objectives.
	'''
	for ind in front:
		ind.crowdingDistance = 0
	for objective in range(len(front[0].fitness)):
		front.sort(key=lambda x: x.fitness[objective])
		fmin = front[0].fitness[objective]
		fmax = front[-1].fitness[objective]
		front[0].crowdingDistance = float("inf")
		front[-1].crowdingDistance = float("inf")
		if fmax > fmin:
			for i in range(1, len(front)-1):
				front[i].crowdingDistance += \
					(front[i+1].fitness[objective] - front[i-1].fitness[objective]) / (fmax-fmin)


def getParetoFrontier(population):
	'''
	Returns the non-dominated Individuals of the population.
	'''
	return [ind for ind in population if not any(dominates(other, ind) for other in population)]


def getOffspring(rng, population, tournament_size, dim_max=9999, init_depth=6):
	'''
	Genetic Operator: Selects a genetic operator and returns a list with the 
	offspring Individuals. The crossover GOs return two Individuals and the
	mutation GO returns one individual. Individuals over the LIMIT_DEPTH are 
	then excluded, making it possible for this method to return an empty list.

	Parameters:
	population (list): A list of Individuals, sorted from best to worse.
	'''
	#print("  >>> Breeding")

	isCross = rng.random()<0.5
	desc = None

	availableXO = [0,1]
	availableMT = [0,1,2] 

	if isCross:
		whichXO = availableXO[ rng.randint(0,len(availableXO)-1 ) ]
		if whichXO == 0:
			desc = STXO(rng, population, tournament_size)
		elif whichXO == 1:
			desc = M6XO(rng, population, tournament_size)
	else:
		whichMut = availableMT[ rng.randint(0,len(availableMT)-1 ) ]
		if whichMut == 0:
			desc = STMUT(rng, population, tournament_size, init_depth)
		elif whichMut == 1:
			desc = M6ADD(rng, population, tournament_size, dim_max, init_depth)
		elif whichMut == 2:
			desc = M6REM(rng, population, tournament_size)
	return desc


def discardIndividualWithInvalidSize(population, min_dim, max_dim, depth_limit):
	ret = []
	for ind in population:
		dimensions = ind.getNumberOfDimensions()
		depth = ind.getDepth() if dimensions > 0 else -1
		if depth <= depth_limit and dimensions >= min_dim and dimensions <= max_dim:
			ret.append(ind)
	return ret


def STXO(rng, population, tournament_size):
	'''
	Randomly selects one node from each of two individuals; swaps the node and
	sub-nodes; and returns the two new Individuals as the offspring.

	Parameters:
	population (list): A list of Individuals, sorted from best to worse.
	'''
	ind1 = tournament(rng, population, tournament_size)
	ind2 = tournament(rng, population, tournament_size)

	d1 = ind1.getDimensions()
	d2 = ind2.getDimensions()

	r1 = rng.randint(0,len(d1)-1)
	r2 = rng.randint(0,len(d2)-1)

	n1 = d1[r1].getRandomNode(rng)
	n2 = d2[r2].getRandomNode(rng)

	n1.swap(n2)

	ret = []
	for d in [d1,d2]:
		i = Individual(ind1.operators, ind1.terminals, ind1.max_depth, ind1.model_class, ind1.fitnesses)
		i.copy(d)
		ret.append(i)
	return ret

def M6XO(rng, population, tournament_size):
	'''
	Randomly selects one dimension from each of two individuals; swaps the 
	dimensions; and returns the two new Individuals as the offspring.

	Parameters:
	population (list): A list of Individuals, sorted from best to worse.
	'''
	ind1 = tournament(rng, population, tournament_size)
	ind2 = tournament(rng, population, tournament_size)

	d1 = ind1.getDimensions()
	d2 = ind2.getDimensions()

	r1 = rng.randint(0,len(d1)-1)
	r2 = rng.randint(0,len(d2)-1)

	d1.append(d2[r2])
	d2.append(d1[r1])
	d1.pop(r1)
	d2.pop(r2)

	ret = []
	for d in [d1,d2]:
		i = Individual(ind1.operators, ind1.terminals, ind1.max_depth, ind1.model_class, ind1.fitnesses)
		i.copy(d)
		ret.append(i)
	return ret

def STMUT(rng, population, tournament_size, init_depth):
	'''
	Randomly selects one node from a single individual; swaps the node with a 
	new, node generated using Grow; and returns the new Individual as the offspring.

	Parameters:
	population (list): A list of Individuals, sorted from best to worse.
	'''
	ind1 = tournament(rng, population, tournament_size)
	d1 = ind1.getDimensions()
	r1 = rng.randint(0,len(d1)-1)
	n1 = d1[r1].getRandomNode(rng)
	n = Node()
	n.create(rng, ind1.operators, ind1.terminals, init_depth)
	n1.swap(n)


	ret = []
	i = Individual(ind1.operators, ind1.terminals, ind1.max_depth, ind1.model_class, ind1.fitnesses)
	i.copy(d1)
	ret.append(i)
	return ret

def M6ADD(rng, population, tournament_size, dim_max, init_depth):
	'''
	Randomly generates a new node using Grow; this node is added to the list of
	dimensions; the new Individual is returned as the offspring.

	Parameters:
	population (list): A list of Individuals, sorted from best to worse.
	'''
	ind1 = tournament(rng, population, tournament_size)
	ret = []

	d1 = ind1.getDimensions()

	if len(d1) >= dim_max:
		# This mutation wont increase the dimensionality of models in the dim limit
		return []

	n = Node()
	n.create(rng, ind1.operators, ind1.terminals, init_depth)
	d1.append(n)

	i = Individual(ind1.operators, ind1.terminals, ind1.max_depth, ind1.model_class, ind1.fitnesses)
	i.copy(d1)
	ret.append(i)

	return ret

def M6REM(rng, population, tournament_size):
	'''
	Randomly selects one dimensions from a single individual; that dimensions is
	removed; the new Individual is returned as the offspring.

	Parameters:
	population (list): A list of Individuals, sorted from best to worse.
	'''
	ind1 = tournament(rng, population, tournament_size)
	ret = []

	d1 = ind1.getDimensions()
	r1 = rng.randint(0,len(d1)-1)
	d1.pop(r1)
		
	i = Individual(ind1.operators, ind1.terminals, ind1.max_depth, ind1.model_class, ind1.fitnesses)
	i.copy(d1)
	ret.append(i)
	
	return ret
