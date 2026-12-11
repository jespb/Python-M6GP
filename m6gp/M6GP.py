from .Individual import Individual
from .GeneticOperators import nonDominatedSort, setCrowdingDistance, getOffspring, discardIndividualWithInvalidSize
import multiprocessing as mp
import time
import matplotlib.pyplot as plt


from .MahalanobisDistanceClassifier import MahalanobisDistanceClassifier

from random import Random
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error
from copy import deepcopy

# 
# By using this file, you are agreeing to this product's EULA
#
# This product can be obtained in https://github.com/jespb/Python-M6GP
#
# Copyright ©2023-2024 J. E. Batista
#


class ClassifierNotTrainedError(Exception):
    """ You tried to use the classifier before training it. """

    def __init__(self, expression, message = ""):
        self.expression = expression
        self.message = message


class M6GP:

	## __INIT__ arguments
	operators = None
	max_initial_depth = None
	population_size = None
	threads: int = None
	random_state: int = 42
	rng = None # random number generator

	max_depth: int = None
	max_generation: int = None
	dim_min: int = None
	dim_max: int = None

	model_class = None 
	fitnesses = None

	verbose = None


	## FIT arguments
	terminals = None

	elite = None
	population = None
	currentGeneration = 0
	bestIndividual: Individual = None

	trainingAccuracyOverTime = None
	testAccuracyOverTime = None
	trainingWaFOverTime = None
	testWaFOverTime = None
	trainingKappaOverTime = None
	testKappaOverTime = None
	trainingMSEOverTime = None
	testMSEOverTime = None
	sizeOverTime = None
	dimensionsOverTime = None
	generationTimes = None
	solutionsPerGeneration = None



	def checkIfTrained(self):
		if self.population == None:
			raise ClassifierNotTrainedError("The classifier must be trained using the fit(Tr_X, Tr_Y) method before being used.")



	def __init__(self, operators=[("+",2),("-",2),("*",2),("/",2)], max_initial_depth = 6, 
		population_size = 500, max_generation = 100, max_depth = 17, tournament_size = 5,
		dim_min = 1, dim_max = 9999, threads=1, random_state = 42, verbose = True, 
		model_class=None, fitnesses=["Accuracy","Size"],
		init_dims="fixed", probe_dims=None, probe_size=10, probe_samples=2000, probe_tol=0.05):

		self.operators = operators

		self.max_initial_depth = max_initial_depth
		self.population_size = population_size
		self.threads = max(1, threads)
		self.random_state = random_state
		self.rng = Random(random_state)
		self.tournament_size = tournament_size

		self.max_depth = max_depth
		self.max_generation = max_generation
		self.dim_min = max(1, dim_min)
		self.dim_max = max(1, dim_max)

		self.model_class = model_class
		if self.model_class is None:
			self.model_class = MahalanobisDistanceClassifier()
		elif "random_state" in getattr(self.model_class, "get_params", dict)():
			# Seed stochastic models (e.g., random forests) so runs are reproducible
			self.model_class = deepcopy(self.model_class)
			self.model_class.set_params(random_state=random_state)

		self.fitnesses = fitnesses

		self.verbose = verbose

		# Number of trees in the initial individuals: "fixed" (dim_min, original), "ramped", "adaptive"
		if init_dims not in ("fixed", "ramped", "adaptive"):
			raise ValueError("init_dims must be 'fixed', 'ramped' or 'adaptive'")
		self.init_dims = init_dims
		self.probe_dims = probe_dims
		self.probe_size = probe_size
		self.probe_samples = probe_samples
		self.probe_tol = probe_tol
		self.dimensionProbe = None





	def __str__(self):
		self.checkIfTrained()
		return str(self.getBestIndividual())
		



	def getCurrentGeneration(self):
		return self.currentGeneration


	def getBestIndividual(self):
		'''
		Returns the final M6GP model.
		'''
		self.checkIfTrained()

		return self.bestIndividual

	def getAccuracyOverTime(self):
		'''
		Returns the training and test accuracy of the best model in each generation.
		'''
		self.checkIfTrained()

		return [self.trainingAccuracyOverTime, self.testAccuracyOverTime]

	def getWaFOverTime(self):
		'''
		Returns the training and test WAF of the best model in each generation.
		'''
		self.checkIfTrained()

		return [self.trainingWaFOverTime, self.testWaFOverTime]

	def getKappaOverTime(self):
		'''
		Returns the training and test kappa values of the best model in each generation.
		'''
		self.checkIfTrained()

		return [self.trainingKappaOverTime, self.testKappaOverTime]

	def getMSEOverTime(self):
		'''
		Returns the training and test mean squared error values of the best model in each generation.
		'''
		self.checkIfTrained()

		return [self.trainingMSEOverTime, self.testMSEOverTime]

	def getSizesOverTime(self):
		'''
		Returns the size and number of dimensions of the best model in each generation.
		'''
		self.checkIfTrained()

		return [self.sizeOverTime, self.dimensionsOverTime]

	def getGenerationTimes(self):
		'''
		Returns the time spent in each generation.
		'''
		self.checkIfTrained()

		return self.generationTimes










	def fit(self,Tr_x, Tr_y, Te_x = None, Te_y = None):
		if self.verbose:
			print("  > Parameters")
			print("    > Random State:       "+str(self.random_state))
			print("    > Operators:          "+str(self.operators))
			print("    > Population Size:    "+str(self.population_size))
			print("    > Max Generation:     "+str(self.max_generation))
			print("    > Max Initial Depth:  "+str(self.max_initial_depth))
			print("    > Max Depth:          "+str(self.max_depth))
			print("    > Minimum Dimensions: "+str(self.dim_min))
			print("    > Maximum Dimensions: "+str(self.dim_max))
			print("    > Wrapped Model:      "+self.model_class.__class__.__name__)
			print("    > Fitnesses:          "+" - ".join(self.fitnesses))
			print("    > Threads:            "+str(self.threads))
			print("    > Initial Dimensions: "+self.init_dims)
			print()

		self.Tr_x = Tr_x
		self.Tr_y = Tr_y
		self.Te_x = Te_x
		self.Te_y = Te_y
		self.terminals = list(Tr_x.columns)


		self.elite = []
		self.population = []

		n_dims = self.initialDimensions()
		while len(self.population) < self.population_size:
			ind = Individual(self.operators, self.terminals, self.max_depth, self.model_class, self.fitnesses)
			ind.create(self.rng, n_dims = n_dims(), depth = self.max_initial_depth)
			self.population.append(ind)

		self.bestIndividual = self.population[0]
		self.bestIndividual.fit(self.Tr_x, self.Tr_y)

		if not self.Te_x is None:
			self.trainingAccuracyOverTime = []
			self.testAccuracyOverTime = []
			self.trainingWaFOverTime = []
			self.testWaFOverTime = []
			self.trainingKappaOverTime = []
			self.testKappaOverTime = []
			self.trainingMSEOverTime = []
			self.testMSEOverTime = []
			self.sizeOverTime = []
			self.dimensionsOverTime = []
			self.generationTimes = []
			self.solutionsPerGeneration = []



		'''
		Training loop for the algorithm.
		'''
		if self.verbose:
			print("  > Running log:\n")

		while self.currentGeneration < self.max_generation:
			if not self.stoppingCriteria():
				t1 = time.time()
				self.nextGeneration()
				t2 = time.time()
				duration = t2-t1
			else:
				duration = 0
			self.currentGeneration += 1
			
			if not self.Te_x is None:
				if self.fitnesses[0] in ["Accuracy", "2FOLD", "WAF"]:
					self.trainingAccuracyOverTime.append(self.bestIndividual.getAccuracy(self.Tr_x, self.Tr_y, pred="Tr"))
					self.testAccuracyOverTime.append(self.bestIndividual.getAccuracy(self.Te_x, self.Te_y, pred="Te"))
					self.trainingWaFOverTime.append(self.bestIndividual.getWaF(self.Tr_x, self.Tr_y, pred="Tr"))
					self.testWaFOverTime.append(self.bestIndividual.getWaF(self.Te_x, self.Te_y, pred="Te"))
					self.trainingKappaOverTime.append(self.bestIndividual.getKappa(self.Tr_x, self.Tr_y, pred="Tr"))
					self.testKappaOverTime.append(self.bestIndividual.getKappa(self.Te_x, self.Te_y, pred="Te"))
					self.trainingMSEOverTime.append(0)
					self.testMSEOverTime.append(0)
				elif self.fitnesses[0] in ["MSE"]:
					self.trainingAccuracyOverTime.append(0)
					self.testAccuracyOverTime.append(0)
					self.trainingWaFOverTime.append(0)
					self.testWaFOverTime.append(0)
					self.trainingKappaOverTime.append(0)
					self.testKappaOverTime.append(0)
					self.trainingMSEOverTime.append(self.bestIndividual.getMSE(self.Tr_x, self.Tr_y, pred="Tr"))
					self.testMSEOverTime.append(self.bestIndividual.getMSE(self.Te_x, self.Te_y, pred="Te"))
				self.sizeOverTime.append(self.bestIndividual.getSize())
				self.dimensionsOverTime.append(self.bestIndividual.getNumberOfDimensions())
				self.generationTimes.append(duration)
				self.solutionsPerGeneration.append( [ind.fitness for ind in self.old_population] )


		# prun the final individual
		#self.getBestIndividual().prun(min_dim = self.dim_min, simp=True)




	def initialDimensions(self):
		'''
		Returns a function that gives the number of trees of each initial individual.
		- fixed:    dim_min trees (original M6GP behaviour; does not use the RNG).
		- ramped:   uniform in [dim_min, largest probe size].
		- adaptive: random individuals with k = dim_min, 2*dim_min, 4*dim_min, ... trees are
		            scored on a held-out half of a training subsample; k* is the smallest k whose
		            best score is within probe_tol of the best over all k (as a fraction of the
		            score range); initial sizes are uniform in [k*/2, 2k*].
		'''
		if self.init_dims == "fixed":
			return lambda: self.dim_min

		grid = self.probe_dims
		if grid is None:
			grid, k = [], self.dim_min
			while k <= min(self.dim_max, 64):
				grid.append(k)
				k *= 2

		if self.init_dims == "ramped":
			return lambda: self.rng.randint(self.dim_min, grid[-1])

		# Held-out probe: training-set fitness would favour more trees by construction
		idx = list(range(len(self.Tr_x)))
		self.rng.shuffle(idx)
		idx = idx[:self.probe_samples]
		half = len(idx)//2
		X = self.Tr_x.iloc[idx]
		Y = self.Tr_y.iloc[idx] if hasattr(self.Tr_y, "iloc") else np.asarray(self.Tr_y)[idx]
		X1, Y1, X2, Y2 = X.iloc[:half], Y[:half], X.iloc[half:], Y[half:]

		scores = []
		for k in grid:
			best = None
			for _ in range(self.probe_size):
				ind = Individual(self.operators, self.terminals, self.max_depth, self.model_class, self.fitnesses)
				ind.create(self.rng, n_dims = k, depth = self.max_initial_depth)
				score = self.probeScore(ind, X1, Y1, X2, Y2)
				best = score if best is None else max(best, score)
			scores.append(best)

		lo, hi = min(scores), max(scores)
		k_star = next(k for k, sc in zip(grid, scores) if sc >= hi - self.probe_tol*(hi-lo))
		a, b = max(self.dim_min, (k_star+1)//2), min(self.dim_max, 2*k_star)

		self.dimensionProbe = {"grid": grid, "scores": scores, "k": k_star, "range": (a, b),
			"evaluations": len(grid)*self.probe_size, "samples": len(idx)}
		if self.verbose:
			print("  > Dimension probe: k*=%d, initial dimensions in [%d, %d]" % (k_star, a, b))
			for k, sc in zip(grid, scores):
				print("    > %3d trees: %.4f" % (k, sc))
			print()

		return lambda: self.rng.randint(a, b)


	def probeScore(self, ind, X1, Y1, X2, Y2):
		'''
		Fits the wrapped model on the individual's features of (X1, Y1) and scores it on (X2, Y2),
		using the metric of the first fitness (MSE, WAF, otherwise accuracy). Higher is better.
		'''
		model = ind.createModel()
		model.fit(ind.convert(X1), Y1)
		pred = model.predict(ind.convert(X2))
		if self.fitnesses[0] == "MSE":
			return -mean_squared_error(Y2, pred)
		if self.fitnesses[0] == "WAF":
			return f1_score(Y2, pred, average="weighted")
		return accuracy_score(Y2, pred)




	def stoppingCriteria(self):
		'''
		Returns True if the stopping criteria was reached.
		'''
		genLimit = self.currentGeneration >= self.max_generation
		#perfectTraining = self.bestIndividual.getFitness() == 1
		
		return genLimit  #or perfectTraining




	def nextGeneration(self):
		'''
		Generation algorithm: the population is sorted; the best individual is pruned;
		the elite is selected; and the offspring are created.
		'''
		begin = time.time()

		# Calculates the accuracy of the population using multiprocessing

		#print("  >> Calculating fitness... ")
		if self.threads > 1:
			#print("Using multiprocessing")
			with mp.Pool(processes= self.threads) as pool:
				results = pool.map(fitIndividuals, [(ind, self.Tr_x, self.Tr_y) for ind in self.population] )
				for i in range(len(self.population)):
					self.population[i].trainingPredictions = results[i][0]
					self.population[i].fitness = results[i][1]
					self.population[i].training_X = self.Tr_x
					self.population[i].training_Y = self.Tr_y
					self.population[i].model = results[i][2]
		else:
			#print("Using a single thread")
			[ ind.fit(self.Tr_x, self.Tr_y) for ind in self.population]
			[ ind.getFitnesses() for ind in self.population ]

		#print("  >> Adding elite to population...")
		self.population.extend(self.elite)

		#print("  >> Updating individual with best performance...")
		for ind in self.population:
			if ind.fitness[0] > self.bestIndividual.fitness[0]:
				self.bestIndividual = ind


		#print("  >> NSGA-II: non-dominated sorting and crowding distance...")
		frontiers = nonDominatedSort(self.population)
		for f in frontiers:
			setCrowdingDistance(f)

		# Crowded-comparison order: lower rank first, then larger crowding distance
		self.population.sort(key=lambda ind: (ind.rank, -ind.crowdingDistance))


		#print("  >> Generating Next Generation...")
		self.elite = frontiers[0]
		newPopulation = []

		while len(newPopulation) < self.population_size:
			offspring = getOffspring(self.rng, self.population, self.tournament_size, self.dim_max, self.max_initial_depth)
			offspring = discardIndividualWithInvalidSize(offspring, self.dim_min, self.dim_max, self.max_depth)
			newPopulation.extend(offspring)
		self.old_population = self.population
		self.population = newPopulation[:self.population_size]

		end = time.time()

		#print("  >> Printing Progress...")
		if self.verbose and self.currentGeneration%1==0:
			if not self.Te_x is None:
				print("   > Gen #%2d:  Fitness: [ %s ] // Tr-Score: %.6f // Te-Score: %.6f  // Time: %.4f" % (self.currentGeneration, " - ".join("%.4f"%x for x in self.bestIndividual.getFitnesses()), self.bestIndividual.getTrainingMeasure(), self.bestIndividual.getTestMeasure(self.Te_x, self.Te_y), end- begin )  )
			else:
				print("   > Gen #%2d:  Fitness: [ %s ] // Tr-Score: %.6f // Time: %.4f" % (self.currentGeneration, " - ".join("%.4f"%x for x in self.bestIndividual.getFitnesses()), self.bestIndividual.getTrainingMeasure(), end- begin )  )
			







	def predict(self, dataset):
		'''
		Returns the predictions for the samples in a dataset.
		'''
		self.checkIfTrained()

		return self.getBestIndividual().predict(dataset)

		return "Population Not Trained" if self.bestIndividual == None else self.bestIndividual.predict(sample)


def fitIndividuals(a):
	ind,x,y = a
	ind.getFitnesses(x,y)

	# Only send back what the fitness computation produced (None otherwise);
	# the parent trains the full model lazily, if it ever needs it
	ret = []
	ret.append(ind.trainingPredictions)
	ret.append(ind.getFitnesses())
	ret.append(ind.model)

	
	return ret 






