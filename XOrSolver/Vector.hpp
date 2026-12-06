#pragma once

#include <iostream>
#include <functional>
#include <stdexcept>
#include <string>

/// <summary>Gets the name of a valid variable or function.</summary>
#define nameof(name) ((void) sizeof(typeid(name)), #name)

/// <summary>Gets the file and line number where the macro is used.</summary>
#define lineinfo __FILE__ + (":" + std::to_string(__LINE__))

/// <summary>
/// A mathematical vector.
/// </summary>
/// <typeparam name="T">The type of the vector elements.</typeparam>
template <typename T>
class Vector
{
private:
	/// <summary>
	/// The length of the vector.
	/// </summary>
	size_t length;

	/// <summary>
	/// The elements of the vector.
	/// </summary>
	T* vector;

	/// <summary>
	/// Sets the last index of the vector to the given element.
	/// </summary>
	/// <param name="index">The the last index of the vector.</param>
	/// <param name="value">The element.</param>
	/// <exception cref="std::overflow_error">The value stream cannot be longer than the size of the vector.</exception>
	/// <exception cref="std::underflow_error">The value stream cannot be shorter than the size of the vector.</exception>
	void maker(size_t index, T value)
	{
		if (index >= length)
			throw std::overflow_error("The value stream cannot be longer than the size of the vector (" + std::to_string(length) + ")!");
		else if (index + 1ull < length)
			throw std::underflow_error("The value stream cannot be shorter than the size of the vector (" + std::to_string(length) + ")!");

		vector[index] = value;
	}

	/// <summary>
	/// Fills the vector with the given elements from the given index.
	/// </summary>
	/// <typeparam name="Args">The type of the collection of the elements.</typeparam>
	/// <param name="index">The first index to fill the elements from.</param>
	/// <param name="value">One element.</param>
	/// <param name="values">The collection of the elements.</param>
	/// <exception cref="std::overflow_error">The value stream cannot be longer than the size of the vector.</exception>
	/// <exception cref="std::underflow_error">The value stream cannot be shorter than the size of the vector.</exception>
	template <typename... Args>
	void maker(size_t index, T value, Args... values)
	{
		if (index >= length)
			throw std::overflow_error("The value stream cannot be longer than the size of the vector (" + std::to_string(length) + ")!");

		vector[index] = value;

		maker(index + 1ull, values...);
	}

public:
	/// <summary>
	/// Creates an empty vector.
	/// </summary>
	inline Vector()
	{
		this->length = 0ull;
		this->vector = nullptr;
	}

	/// <summary>
	/// Creates a vector with the given size.
	/// </summary>
	/// <param name="length">The size of the vector.</param>
	inline Vector(const size_t length)
	{
		this->length = length;
		this->vector = this->length > 0ull ? new T[this->length]{} : nullptr;
	}

	/// <summary>
	/// Creates a vector identical to the given vector.
	/// </summary>
	/// <param name="other">The vector.</param>
	Vector(const Vector& other)
	{
		this->length = other.length;
		this->vector = new T[length];

		for (size_t i = 0ull; i < this->length; ++i)
			this->vector[i] = other.vector[i];
	}

	/// <summary>
	/// Deconstructs this vector.
	/// </summary>
	inline ~Vector() { delete[] vector; }

	/// <returns>The length of this vector.</returns>
	inline size_t getLength() const { return length; }

	/// <summary>
	/// Fills the vector with the given elements.
	/// </summary>
	/// <typeparam name="Args">The type of the collection of the elements.</typeparam>
	/// <param name="values">The collection of the elements.</param>
	/// <returns>This vector.</returns>
	/// <exception cref="std::overflow_error">The value stream cannot be longer than the size of the vector.</exception>
	/// <exception cref="std::underflow_error">The value stream cannot be shorter than the size of the vector.</exception>
	template <typename... Args>
	inline Vector<T>& make(Args... values)
	{
		maker(0ull, values...);

		return *this;
	}

	/// <summary>
	/// Gets one element of the vector by the given index.
	/// </summary>
	/// <param name="index">The index.</param>
	/// <returns>A copy of the element.</returns>
	/// <exception cref="std::out_of_range">The index cannot be larger than the size of the vector!</exception>
	inline T at(const size_t index) const
	{
		if (index >= length)
		{
			throw std::out_of_range(lineinfo + " The '" + nameof(index) + "' (" + std::to_string(index) +
				") cannot be larger than the size of the vector (" + std::to_string(length) + ")!");
		}

		return vector[index];
	}

	/// <summary>
	/// Sets one element of the vector to the given value.
	/// </summary>
	/// <param name="index">The index of the element.</param>
	/// <param name="value">The value.</param>
	/// <returns>This vector.</returns>
	/// <exception cref="std::out_of_range">The index cannot be larger than the size of the vector!</exception>
	inline Vector<T>& put(const size_t index, const T value)
	{
		if (index >= length)
		{
			throw std::out_of_range(lineinfo + " The '" + nameof(index) + "' (" + std::to_string(index) +
				") cannot be larger than the size of the vector (" + std::to_string(length) + ")!");
		}

		vector[index] = value;

		return *this;
	}

	/// <summary>
	/// Adds two vectors.
	/// </summary>
	/// <param name="a">The first vector.</param>
	/// <param name="b">The second vector.</param>
	/// <returns>The created vector.</returns>
	/// <exception cref="std::length_error">The size of the vectors must be equal.</exception>
	static Vector<T> add(const Vector<T>& a, const Vector<T>& b)
	{
		if (a.length != b.length)
		{
			throw std::length_error(lineinfo + " The size of '" + nameof(a) + "' (" + std::to_string(a.length) +
				") must be equal to the size of '" + nameof(b) + "' (" + std::to_string(b.length) + ")!");
		}

		Vector<T> result(a.length);

		for (size_t i = 0ull; i < result.length; ++i)
			result.vector[i] = a.vector[i] + b.vector[i];

		return result;
	}

	/// <summary>
	/// Subtracts two vectors.
	/// </summary>
	/// <param name="a">The first vector.</param>
	/// <param name="b">The second vector.</param>
	/// <returns>The created vector.</returns>
	/// <exception cref="std::length_error">The size of the vectors must be equal.</exception>
	static Vector<T> subtract(const Vector<T>& a, const Vector<T>& b)
	{
		if (a.length != b.length)
		{
			throw std::length_error(lineinfo + " The size of '" + nameof(a) + "' (" + std::to_string(a.length) +
				") must be equal to the size of '" + nameof(b) + "' (" + std::to_string(b.length) + ")!");
		}

		Vector<T> result(a.length);

		for (size_t i = 0ull; i < result.length; ++i)
			result.vector[i] = a.vector[i] - b.vector[i];

		return result;
	}

	/// <summary>
	/// Calculates the product of two vectors.
	/// </summary>
	/// <param name="a">The first vector.</param>
	/// <param name="b">The second vector.</param>
	/// <returns>The result value.</returns>
	/// <exception cref="std::length_error">The size of the vectors must be equal.</exception>
	static T product(const Vector<T>& a, const Vector<T>& b)
	{
		if (a.length != b.length)
		{
			throw std::length_error(lineinfo + " The size of '" + nameof(a) + "' (" + std::to_string(a.length) +
				") must be equal to the size of '" + nameof(b) + "' (" + std::to_string(b.length) + ")!");
		}

		T result{};

		for (size_t i = 0ull; i < a.length; ++i)
			result = result + a.vector[i] * b.vector[i];

		return result;
	}

	/// <summary>
	/// Scales the elements of a vector by a value.
	/// </summary>
	/// <param name="a">The vector.</param>
	/// <param name="b">The value.</param>
	/// <returns>The created vector.</returns>
	static Vector<T> scale(const Vector<T>& a, const T b)
	{
		Vector<T> result(a.length);

		for (size_t i = 0ull; i < a.length; ++i)
			result.vector[i] = a.vector[i] * b;

		return result;
	}

	/// <summary>
	/// Scales the elements of a vector by the corresponding elements of another vector.
	/// </summary>
	/// <param name="a">The vector to scale.</param>
	/// <param name="b">The vector to scale by.</param>
	/// <returns>The created vector.</returns>
	/// <exception cref="std::length_error">The size of the vectors must be equal.</exception>
	static Vector<T> scale(const Vector<T>& a, const Vector<T>& b)
	{
		if (a.length != b.length)
		{
			throw std::length_error(lineinfo + " The size of '" + nameof(a) + "' (" + std::to_string(a.length) +
				") must be equal to the size of '" + nameof(b) + "' (" + std::to_string(b.length) + ")!");
		}

		Vector<T> result(a.length);

		for (size_t i = 0ull; i < a.length; ++i)
			result.vector[i] = a.vector[i] * b.vector[i];

		return result;
	}

	/// <summary>
	/// Applies a function to each element of the given vector.
	/// </summary>
	/// <param name="a">The vector.</param>
	/// <param name="predicate">The function.</param>
	/// <returns>The created vector.</returns>
	static Vector<T> apply(const Vector<T>& a, std::function<T(const T)> predicate)
	{
		Vector<T> result(a.length);

		for (size_t i = 0ull; i < a.length; ++i)
			result.vector[i] = predicate(a.vector[i]);

		return result;
	}

	Vector<T>& operator=(const Vector<T>& other)
	{
		if (this == &other)
			return *this;

		T* newVector = nullptr;

		if (other.length > 0ull)
		{
			newVector = new T[other.length];

			for (size_t i = 0ull; i < other.length; ++i)
				newVector[i] = other.vector[i];
		}

		delete[] vector;

		length = other.length;
		vector = newVector;

		return *this;
	}

	inline Vector<T> operator+(const Vector<T>& b) const { return Vector<T>::add(*this, b); }

	inline Vector<T> operator-(const Vector<T>& b) const { return Vector<T>::subtract(*this, b); }

	inline T operator*(const Vector<T>& b) const { return Vector<T>::product(*this, b); }
};

template <typename T>
std::ostream& operator<<(std::ostream& out, const Vector<T>& a)
{
	out << "[ ";

	if (a.getLength() > 0ull)
		out << a.at(0ull);

	for (size_t i = 1ull; i < a.getLength(); ++i)
		out << ", " << a.at(i);

	out << " ]";

	return out;
}