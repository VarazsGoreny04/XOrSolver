#pragma once

#define _USE_MATH_DEFINES
#include <math.h>
#include <vector>
#include <iostream>
#include <fstream>
#include <stdexcept>
#include <stdlib.h>
#include <string>
#include <sstream>
#include "Vector.hpp"
#include "Matrix.hpp"

/// <summary>
/// A neural network.
/// </summary>
struct NeuralNetwork
{
private:
	/// <summary>
	/// A partial result of the forward-propagation between two layers.
	/// </summary>
	struct LayerResults
	{
	public:
		/// <summary>
		/// The weighted inputs.
		/// </summary>
		Vector<float> weightedInputs;

		/// <summary>
		/// The activation values.
		/// </summary>
		Vector<float> activationValues;

		// The derivatives of the weighted inputs are the previous activation values

		/// <summary>
		/// The derivative of the activation values.
		/// </summary>
		Vector<float> dActivationValues;

		/// <summary>
		/// Creates a LayerResults instance.
		/// </summary>
		inline LayerResults()
		{
			this->weightedInputs = Vector<float>();
			this->activationValues = Vector<float>();
			this->dActivationValues = Vector<float>();
		}

		/// <summary>
		/// Creates a LayerResults instance by the activation values.
		/// </summary>
		/// <param name="activationValues">The activation values.</param>
		inline LayerResults(const Vector<float>& activationValues)
		{
			this->weightedInputs = Vector<float>();
			this->activationValues = activationValues;
			this->dActivationValues = Vector<float>();
		}

		/// <summary>
		/// Creates a LayerResults instance by the given values.
		/// </summary>
		/// <param name="weightedInputs">The weighted inputs.</param>
		/// <param name="activationValues">The activation values.</param>
		/// <param name="dActivationValues">The derivative of the activation values.</param>
		inline LayerResults(const Vector<float>& weightedInputs, const Vector<float>& activationValues, const Vector<float>& dActivationValues)
		{
			this->weightedInputs = weightedInputs;
			this->activationValues = activationValues;
			this->dActivationValues = dActivationValues;
		}

		/// <summary>
		/// Deconstructs this LayerResults.
		/// </summary>
		inline ~LayerResults() {}
	};

	/// <summary>
	/// The number of layers in the network, NOT including the input layer.
	/// </summary>
	size_t layers;

	/// <summary>
	/// The number of neurons in the input layer.
	/// </summary>
	size_t inputs;

	/// <summary>
	/// The number of neurons in the output layer.
	/// </summary>
	size_t outputs;

	/// <summary>
	/// The weights of the network in matrix forms.
	/// The weights of a certain layer can be accessed by the index of the layer to get a matrix of weights out of the vector.
	/// The rows of the matrix contain the weights going out from the neuron of the previous layer.
	/// The columns of the matrix contain the weights arriving to the neuron of the next layer.
	/// </summary>
	Vector<Matrix<float>> weights;

	/// <summary>
	/// The biases of the network in vector forms.
	/// The biases of a certain layer can be accessed by the index of the layer to get a vector of biases out of the outer vector.
	/// </summary>
	Vector<Vector<float>> biases;

	/// <summary>
	/// The learning rate of the backpropagation algorithm.
	/// </summary>
	float learningRate;

	/// <summary>
	/// Creates a random value between -e and e.
	/// </summary>
	/// <returns>The created value.</returns>
	static float randE()
	{
		const double random = 2.f * ((double)rand() / RAND_MAX) - 1.f;
		const double cubedRandom = random * random * random;

		return (float)(cubedRandom * M_E);
	}

	/// <summary>
	/// The activation function of the backpropagation.
	/// </summary>
	/// <param name="xs">The input values.</param>
	/// <returns>The crated values.</returns>
	static inline Vector<float> activation(const Vector<float> xs) { return Vector<float>::apply(xs, [](float x) -> float { return 1.f / (1.f + expf(-x)); }); }

	/// <summary>
	/// The the derivative of the activation function of the backpropagation.
	/// </summary>
	/// <param name="xs">The input values.</param>
	/// <returns>The crated values.</returns>
	static inline Vector<float> activationDerivative(const Vector<float> xs)
	{
		const Vector<float> activated = activation(xs);

		return Vector<float>::apply(activated, [](float x) -> float { return  x * (1.f - x); });
	}

	/// <summary>
	/// The loss/cost function.
	/// </summary>
	/// <param name="expected">The expected values.</param>
	/// <param name="predicted">The predicted values.</param>
	/// <returns>The squared difference between the expected and predicted values.</returns>
	static inline Vector<float> loss(const Vector<float> expected, const  Vector<float> predicted)
	{
		const Vector<float> loss = predicted - expected;

		return Vector<float>::scale(loss, loss);
	}

	/// <summary>
	/// The derivative of the loss/cost function.
	/// </summary>
	/// <param name="expected">The expected values.</param>
	/// <param name="predicted">The predicted values.</param>
	/// <returns>The derivative of the squared difference between the expected and predicted values.</returns>
	static inline Vector<float> lossDerivative(const Vector<float> expected, const Vector<float> predicted)
	{
		const Vector<float> loss = predicted - expected;

		return Vector<float>::scale(loss, 2.f);
	}

	/// <summary>
	/// Forward-propagates the network and saves every partial result to a structure.
	/// </summary>
	/// <param name="input">The inputs of the network.</param>
	/// <returns>The saved structure.</returns>
	/// <exception cref="std::length_error">The size of the input must be equal to the size of the input layer.</exception>
	std::vector<LayerResults> getPartialResults(const Vector<float>& input) const
	{
		if (input.getLength() != inputs)
		{
			throw std::length_error(lineinfo + " The size of the '" + nameof(input) + "' (" + std::to_string(input.getLength()) +
				") must be equal to the size of the input layer (" + std::to_string(inputs) + ")!");
		}

		Vector<float> activationValues(input);

		std::vector<LayerResults> result{ LayerResults(activationValues) };

		for (size_t i = 0ull; i < layers; ++i)
		{
			const Matrix<float> weights = this->weights.at(i);
			const Vector<float> biases = this->biases.at(i);

			const Vector<float> weightedInputs = weights * activationValues + biases;
			activationValues = activation(weightedInputs);
			const Vector<float> dActivationValues = activationDerivative(weightedInputs);

			result.push_back(LayerResults(weightedInputs, activationValues, dActivationValues));
		}

		return result;
	}

	/// <summary>
	/// Back-propagates the network. Calculates the weight and bias changes but only using one data.
	/// </summary>
	/// <param name="xs">The input.</param>
	/// <param name="ys">The expected output.</param>
	/// <param name="weightChanges">The calculated weight changes.</param>
	/// <param name="biasChanges">The calculated bias changes.</param>
	/// <exception cref="std::length_error">
	/// The size of the input must be equal to the size of the input layer
	/// - and -
	/// the size of the output must be equal to the size of the output layer
	/// - and -
	/// the size of the weightChanges and the biasChanges must be equal to the size of the layers.
	/// </exception>
	void backwardOneData(const Vector<float>& input, const Vector<float>& output, Vector<Matrix<float>>& weightChanges, Vector<Vector<float>>& biasChanges) const
	{
		if (input.getLength() != inputs)
		{
			throw std::length_error(lineinfo + " The size of the '" + nameof(input) + "' (" + std::to_string(input.getLength()) +
				") must be equal to the size of the input layer (" + std::to_string(inputs) + ")!");
		}
		else if (output.getLength() != outputs)
		{
			throw std::length_error(lineinfo + " The size of the '" + nameof(output) + "' (" + std::to_string(output.getLength()) +
				") must be equal to the size of the output layer (" + std::to_string(outputs) + ")!");
		}
		else if (weightChanges.getLength() != layers)
		{
			throw std::length_error(lineinfo + " The size of the '" + nameof(weightChanges) + "' (" + std::to_string(weightChanges.getLength()) +
				") must be equal to the size of the '" + nameof(layers) + "' (" + std::to_string(layers) + ")!");
		}
		else if (biasChanges.getLength() != layers)
		{
			throw std::length_error(lineinfo + " The size of the '" + nameof(biasChanges) + "' (" + std::to_string(biasChanges.getLength()) +
				") must be equal to the size of the '" + nameof(layers) + "' (" + std::to_string(layers) + ")!");
		}

		std::vector<LayerResults> partialResults = getPartialResults(input);
		Vector<float> deltaVector;

		std::vector<LayerResults>::iterator layerResult = --(partialResults.end());

		{
			deltaVector = Vector<float>::scale(lossDerivative(output, (*layerResult).activationValues), (*layerResult).dActivationValues);

			weightChanges.put(layers - 1ull, Matrix<float>::gradient(deltaVector, (*(--layerResult)).activationValues));
			biasChanges.put(layers - 1ull, deltaVector);
		}

		for (size_t layer = layers - 1ull; layer-- > 0ull;)
		{
			deltaVector = Vector<float>::scale(Matrix<float>::transpose(weights.at(layer + 1ull)) * deltaVector, (*layerResult).dActivationValues);

			weightChanges.put(layer, Matrix<float>::gradient(deltaVector, (*(--layerResult)).activationValues));
			biasChanges.put(layer, deltaVector);
		}
	}

public:
	/// <summary>
	/// Creates a NeuralNetwork by the given values.
	/// </summary>
	/// <param name="layers">The number of neurons in each layer.</param>
	/// <param name="learningRate">The learning rate of the backpropagation algorithm.</param>
	/// <exception cref="std::length_error">The size of the layers cannot be 0.</exception>
	NeuralNetwork(const std::vector<size_t>& layers, float learningRate)
	{
		if (layers.size() < 1ull)
			throw std::length_error(lineinfo + " The size of the '" + nameof(layers) + "' cannot be 0! Cannot create an empty network!");

		this->layers = layers.size() - 1ull;
		this->inputs = layers[0ull];
		this->outputs = layers[this->layers];

		this->weights = Vector<Matrix<float>>(this->layers);
		this->biases = Vector<Vector<float>>(this->layers);

		size_t prev = layers.at(0ull);
		size_t next;

		for (size_t i = 1ull; i <= this->layers; ++i)
		{
			next = layers[i];

			Matrix<float> currentWeights(prev, next);
			Vector<float> currentBiases(next);

			for (size_t y = 0ull; y < next; ++y)
			{
				for (size_t x = 0ull; x < prev; ++x)
					currentWeights.put(x, y, randE());
			}

			this->weights.put(i - 1ull, currentWeights);
			this->biases.put(i - 1ull, currentBiases);

			prev = next;
		}

		this->learningRate = learningRate;
	}

	/// <summary>
	/// Deconstructs this NeuralNetwork.
	/// </summary>
	inline ~NeuralNetwork() {}

	/// <summary>
	/// Forward-propagates the network.
	/// </summary>
	/// <param name="input">The inputs of the network.</param>
	/// <returns>The computed output.</returns>
	/// <exception cref="std::length_error">The size of the input must be equal to the size of the input layer.</exception>
	Vector<float> forward(const Vector<float>& input) const
	{
		if (input.getLength() != inputs)
		{
			throw std::length_error(lineinfo + " The size of the '" + nameof(input) + "' (" + std::to_string(input.getLength()) +
				") must be equal to the size of the input layer (" + std::to_string(inputs) + ")!");
		}

		Vector<float> result(input);

		for (size_t i = 0ull; i < layers; ++i)
		{
			const Matrix<float> weight = Matrix<float>(weights.at(i));
			const Vector<float> bias = Vector<float>(biases.at(i));

			result = activation(weight * result + bias);
		}

		return result;
	}

	/// <summary>
	/// Calculates the loss function for all of the inputs in the dataset.
	/// </summary>
	/// <param name="dataset">The set of input and expected output values in a matrix.</param>
	/// <returns>The value of the total loss.</returns>
	/// <exception cref="std::length_error">
	/// The X size of the dataset must be 2
	/// - and -
	/// the size of the input must be equal to the size of the input layer.
	/// </exception>
	float totalLoss(const Matrix<Vector<float>>& dataset) const
	{
		if (dataset.getLengthX() != 2ull)
			throw std::length_error(lineinfo + " The X size of the '" + nameof(dataset) + "' (" + std::to_string(dataset.getLengthX()) + ") must be 2!");

		float totalLoss = 0.f;

		for (size_t i = 0ull; i < dataset.getLengthY(); ++i)
		{
			const Vector<float> temp = loss(dataset.at(1ull, i), forward(dataset.at(0ull, i)));

			for (size_t i = 0ull; i < temp.getLength(); ++i)
				totalLoss += temp.at(i);
		}

		return totalLoss / dataset.getLengthY();
	}

	/// <summary>
	/// Back-propagates the network.
	/// </summary>
	/// <param name="dataset">The set of input and expected output values in a matrix.</param>
	/// <returns>The new total loss.</returns>
	/// <exception cref="std::length_error">
	/// The X size of the dataset must be 2
	/// - and
	/// the size of the input must be equal to the size of the input layer
	/// - and -
	/// the size of the output must be equal to the size of the output layer
	/// - and -
	/// the size of the weightChanges and the biasChanges must be equal to the size of the layers.
	/// </exception>
	float backward(const Matrix<Vector<float>>& dataset)
	{
		if (dataset.getLengthX() != 2ull)
			throw std::length_error(lineinfo + " The X size of the '" + nameof(dataset) + "' (" + std::to_string(dataset.getLengthX()) + ") must be 2!");

		Vector<Matrix<float>> allWeightChanges = Vector<Matrix<float>>(weights.getLength());
		Vector<Vector<float>> allBiasChanges = Vector<Vector<float>>(biases.getLength());

		if (dataset.getLengthY() > 0ull)
			backwardOneData(dataset.at(0ull, 0ull), dataset.at(1ull, 0ull), allWeightChanges, allBiasChanges);

		for (size_t i = 1ull; i < dataset.getLengthY(); ++i)
		{
			Vector<Matrix<float>> weightChanges = Vector<Matrix<float>>(weights.getLength());
			Vector<Vector<float>> biasChanges = Vector<Vector<float>>(biases.getLength());

			backwardOneData(dataset.at(0ull, i), dataset.at(1ull, i), weightChanges, biasChanges);

			allWeightChanges = allWeightChanges + weightChanges;
			allBiasChanges = allBiasChanges + biasChanges;
		}

		const float scalar = learningRate / dataset.getLengthY();

		weights = weights - Vector<Matrix<float>>::apply(allWeightChanges,
			[scalar](const Matrix<float>& A) -> Matrix<float> { return Matrix<float>::scale(A, scalar); });
		biases = biases - Vector<Vector<float>>::apply(allBiasChanges,
			[scalar](const Vector<float>& a) -> Vector<float> { return Vector<float>::scale(a, scalar); });

		return totalLoss(dataset);
	}

	/// <summary>
	/// Saves a neural network to a file.
	/// </summary>
	/// <param name="nn">The neural network.</param>
	/// <param name="fileName">The name of the file.</param>
	/// <exception cref="std::runtime_error">Error opening the file.</exception>
	static void saveToFile(const NeuralNetwork& nn, const char* fileName)
	{
		std::ofstream file(fileName);

		if (!file.is_open())
			throw std::runtime_error("Error opening the file (" + std::string(fileName) + ")!");

		const size_t length = nn.biases.getLength();

		for (size_t i = 0ull; i < length; ++i)
			file << nn.weights.at(i).getLengthX() << '\t';
		file << nn.weights.at(length - 1ull).getLengthY() << '\n';

		file << nn.learningRate << '\n';

		for (size_t i = 0ull; i < length; ++i)
		{
			const Matrix<float> temp = nn.weights.at(i);

			for (size_t y = 0ull; y < length; ++y)
			{
				for (size_t x = 0ull; x < length - 1ull; ++x)
					file << temp.at(x, y) << '\t';
				file << temp.at(length - 1ull, y) << '\n';
			}
		}

		for (size_t i = 0ull; i < length; ++i)
		{
			const Vector<float> temp = nn.biases.at(i);

			for (size_t y = 0ull; y < length - 1ull; ++y)
				file << temp.at(y) << '\t';
			file << temp.at(length - 1ull) << '\n';
		}

		file.close();
	}

	/// <summary>
	/// Loads a neural network form a file.
	/// </summary>
	/// <param name="fileName">The name of the file.</param>
	/// <returns>The neural network.</returns>
	/// <exception cref="std::runtime_error">
	/// Error opening the file
	/// - or -
	/// the data in the file is corrupted.
	/// </exception>
	static NeuralNetwork loadFromFile(const char* fileName)
	{
		std::ifstream file(fileName);

		if (!file.is_open())
			throw std::runtime_error("Error opening the file (" + std::string(fileName) + ")!");

		std::string line;

		if (!std::getline(file, line))
			throw std::runtime_error("The data in the file (" + std::string(fileName) + ") is corrupted!");

		std::vector<size_t> layers;

		{
			std::stringstream lineStream(line);
			std::string token;

			while (std::getline(lineStream, token, '\t'))
				layers.push_back(stoi(token));
		}

		float learningRate;

		if (std::getline(file, line))
			learningRate = stof(line);
		else
			throw std::runtime_error("The data in the file (" + std::string(fileName) + ") is corrupted!");

		const size_t layerCount = layers.size();
		Vector<Matrix<float>> weights(layerCount - 1ull);
		Vector<Vector<float>> biases(layerCount - 1ull);

		{
			size_t prevLayerSize = layers.at(0ull);
			size_t nextLayerSize;

			for (size_t i = 1ull; i < layerCount; ++i)
			{
				nextLayerSize = layers.at(i);
				Matrix<float> layerWeights(prevLayerSize, nextLayerSize);

				for (size_t y = 0ull; y < nextLayerSize; ++y)
				{
					if (!std::getline(file, line))
						throw std::runtime_error("The data in the file (" + std::string(fileName) + ") is corrupted!");

					std::vector<float> tokens;

					{
						std::stringstream lineStream(line);
						std::string token;

						while (std::getline(lineStream, token, '\t'))
							tokens.push_back(stof(token));
					}

					if (tokens.size() != prevLayerSize)
						throw std::runtime_error("The data in the file (" + std::string(fileName) + ") is corrupted!");

					for (size_t x = 0ull; x < prevLayerSize; ++x)
						layerWeights.put(x, y, tokens[x]);
				}

				weights.put(i - 1ull, layerWeights);
				prevLayerSize = nextLayerSize;
			}
		}

		{
			size_t layerSize;

			for (size_t i = 1ull; i < layerCount; ++i)
			{
				layerSize = layers.at(i);
				Vector<float> layerBiases(layerSize);

				if (!std::getline(file, line))
					throw std::runtime_error("The data in the file (" + std::string(fileName) + ") is corrupted!");

				std::vector<float> tokens;

				{
					std::stringstream lineStream(line);
					std::string token;

					while (std::getline(lineStream, token, '\t'))
						tokens.push_back(stof(token));
				}

				if (tokens.size() != layerSize)
					throw std::runtime_error("The data in the file (" + std::string(fileName) + ") is corrupted!");

				for (size_t x = 0ull; x < layerSize; ++x)
					layerBiases.put(x, tokens[x]);

				biases.put(i - 1ull, layerBiases);
			}
		}

		file.close();

		NeuralNetwork nn(layers, learningRate);
		nn.weights = weights;
		nn.biases = biases;

		return nn;
	}

	/// <summary>
	/// Builds a network and trains it on the given dataset.
	/// </summary>
	/// <param name="layers">The number of neurons in each layer.</param>
	/// <param name="learningRate">The learning rate of the backpropagation.</param>
	/// <param name="dataset">The set of input and expected output values in a matrix.</param>
	/// <exception cref="std::length_error">
	/// The X size of the dataset must be 2
	/// - and
	/// the size of the input must be equal to the size of the input layer
	/// - and -
	/// the size of the output must be equal to the size of the output layer
	/// - and -
	/// the size of the weightChanges and the biasChanges must be equal to the size of the layers.
	/// </exception>
	static void run(const std::vector<size_t>& layers, float learningRate, const Matrix<Vector<float>>& dataset)
	{
		NeuralNetwork n(layers, learningRate);

		std::cout << "Initial weights: " << n.weights << std::endl
			<< "Initial biases: " << n.biases << std::endl << std::endl;

		float loss = 1.f;
		for (size_t i = 0ull; i < 1e+3 && loss > 1e-6; ++i)
		{
			loss = n.backward(dataset);

			//std::cout << "Current loss: " << loss << "  Current weights: " << n.weights << "  Current biases: " << n.biases << std::endl << std::endl;
		}

		//NeuralNetwork n = NeuralNetwork::loadFromFile("nn.txt");

		std::cout << "----------------------------" << std::endl << "Final loss: " << n.totalLoss(dataset) << std::endl;

		for (size_t i = 0ull; i < dataset.getLengthY(); ++i)
			std::cout << dataset.at(0ull, i) << " - " << dataset.at(1ull, i) << " : " << n.forward(dataset.at(0ull, i)) << std::endl;

		std::cout << std::endl << "Final weights: " << n.weights << std::endl
			<< "Final biases: " << n.biases << std::endl << std::endl;

		//NeuralNetwork::saveToFile(n, "nn.txt");
	}
};